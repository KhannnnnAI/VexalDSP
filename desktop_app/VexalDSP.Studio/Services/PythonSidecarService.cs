using System;
using System.Collections.Concurrent;
using System.Collections.ObjectModel;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Avalonia.Threading;
using VexalDSP.Studio.Interop;

namespace VexalDSP.Studio.Services;

public sealed class PythonSidecarService : IAsyncDisposable
{
    private Process? _process;
    private WindowsJobObject? _job;
    private CancellationTokenSource? _lifecycleCts;
    private readonly object _gate = new();
    private bool _disposed;
    private readonly ConcurrentQueue<string> _pendingLogs = new();
    private readonly Timer _logFlushTimer;
    private int _logFlushScheduled;

    public PythonSidecarService()
    {
        _logFlushTimer = new Timer(_ => ScheduleLogFlush(), null, 120, 120);
    }

    public int Port { get; private set; }
    public string BaseUrl => $"http://127.0.0.1:{Port}";
    public string WebSocketBaseUrl => $"ws://127.0.0.1:{Port}";
    public string RepoRoot { get; private set; } = string.Empty;
    public string OutputDirectory => Path.Combine(RepoRoot, "output");
    public bool IsRunning => _process is { HasExited: false };

    public ObservableCollection<string> LogLines { get; } = new();
    public event Action<string>? LogAppended;

    public async Task StartAsync(CancellationToken ct = default)
    {
        if (IsRunning)
            return;

        RepoRoot = ResolveRepoRoot();
        string pythonExe = ResolvePythonExecutable(RepoRoot);
        string serverScript = ResolveServerScript(RepoRoot);

        Port = FindFreeTcpPort();
        AppendLog($"[Sidecar] RepoRoot: {RepoRoot}");
        AppendLog($"[Sidecar] Python:   {pythonExe}");
        AppendLog($"[Sidecar] Script:   {serverScript}");
        AppendLog($"[Sidecar] Binding:  http://127.0.0.1:{Port} (Host PID={Environment.ProcessId})");

        var psi = new ProcessStartInfo
        {
            FileName = pythonExe,
            Arguments = $"-u \"{serverScript}\" --host 127.0.0.1 --port {Port} --parent-pid {Environment.ProcessId}",
            WorkingDirectory = RepoRoot,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };
        psi.Environment["PYTHONUTF8"] = "1";
        psi.Environment["PYTHONIOENCODING"] = "utf-8";

        var proc = new Process { StartInfo = psi, EnableRaisingEvents = true };
        proc.OutputDataReceived += (_, e) =>
        {
            if (!string.IsNullOrEmpty(e.Data))
                AppendLog(e.Data);
        };
        proc.ErrorDataReceived += (_, e) =>
        {
            if (!string.IsNullOrEmpty(e.Data))
                AppendLog(e.Data);
        };
        proc.Exited += (_, _) =>
        {
            AppendLog($"[Sidecar] Python process exited (code={TryGetExitCode(proc)}).");
        };

        var job = new WindowsJobObject();
        var lifeCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        lock (_gate)
        {
            if (_disposed)
            {
                job.Dispose();
                lifeCts.Dispose();
                return;
            }
            _lifecycleCts?.Dispose();
            _lifecycleCts = lifeCts;
            _job?.Dispose();
            _job = job;
            _process = proc;
        }

        if (!proc.Start())
        {
            job.Dispose();
            throw new InvalidOperationException("Không thể khởi chạy tiến trình Python AI Sidecar.");
        }

        // Bind entire Python process tree (venv stub + real python.exe + ffmpeg) to Windows Kernel Job Object
        bool bound = job.AssignProcess(proc);
        AppendLog(bound
            ? $"[Sidecar] Bound PID {proc.Id} to Windows Kernel Job Object (KILL_ON_JOB_CLOSE)."
            : $"[Sidecar] Warning: could not bind PID {proc.Id} to Job Object; using Watchdog + ForceKill.");

        proc.BeginOutputReadLine();
        proc.BeginErrorReadLine();

        // Wait until FastAPI /api/health responds (up to 60 seconds for cold torch/OpenVINO import)
        using var probeHandler = new SocketsHttpHandler { UseProxy = false };
        using var probeClient = new HttpClient(probeHandler) { Timeout = TimeSpan.FromSeconds(3) };
        var deadline = DateTime.UtcNow.AddSeconds(60);
        var waitToken = lifeCts.Token;
        while (DateTime.UtcNow < deadline && !waitToken.IsCancellationRequested)
        {
            if (proc.HasExited)
                throw new InvalidOperationException($"Python AI Sidecar đã thoát sớm với mã {proc.ExitCode}. Kiểm tra tab Engine Console.");

            try
            {
                using var resp = await probeClient.GetAsync($"{BaseUrl}/api/health", waitToken).ConfigureAwait(false);
                if (resp.IsSuccessStatusCode)
                {
                    AppendLog("[Sidecar] Python AI/DSP Engine ONLINE & READY.");
                    return;
                }
            }
            catch
            {
                // Still warming up
            }

            try
            {
                await Task.Delay(350, waitToken).ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                break;
            }
        }

        if (waitToken.IsCancellationRequested || _disposed)
            return;

        throw new TimeoutException("Python AI Sidecar không phản hồi /api/health trong 60 giây.");
    }

    public async Task RestartAsync(CancellationToken ct = default)
    {
        await ShutdownAsync();
        await StartAsync(ct);
    }

    public Task ShutdownAsync()
        => Task.Run(ShutdownSync);

    /// <summary>
    /// Non-deadlocking synchronous shutdown safe to invoke from UI Closing/Exit/ProcessExit handlers.
    /// Sends a fast graceful /api/shutdown, then unconditionally kills the entire process tree
    /// and terminates the Windows Kernel Job Object so ZERO python.exe processes remain.
    /// </summary>
    public void ShutdownSync()
    {
        Process? proc;
        WindowsJobObject? job;
        int port;
        lock (_gate)
        {
            try { _lifecycleCts?.Cancel(); } catch { }
            proc = _process;
            job = _job;
            port = Port;
            _process = null;
            _job = null;
        }

        try
        {
            if (proc is not null && !proc.HasExited && port > 0)
            {
                try
                {
                    using var shutdownHandler = new SocketsHttpHandler { UseProxy = false };
                    using var http = new HttpClient(shutdownHandler) { Timeout = TimeSpan.FromMilliseconds(900) };
                    using var req = new HttpRequestMessage(HttpMethod.Post, $"http://127.0.0.1:{port}/api/shutdown");
                    http.Send(req);
                }
                catch
                {
                    // Ignore transport error if process is still booting or exits immediately
                }

                try { proc.WaitForExit(1200); } catch { }
            }

            if (proc is not null && !proc.HasExited)
            {
                try { proc.Kill(entireProcessTree: true); } catch { }
                try { proc.WaitForExit(1000); } catch { }
            }
        }
        catch
        {
        }
        finally
        {
            // Kernel-level kill of ALL processes in the Job Object (venv stub + real python.exe + children)
            try { job?.TerminateAll(0); } catch { }
            try { job?.Dispose(); } catch { }
            try { proc?.Dispose(); } catch { }
        }
    }

    public async ValueTask DisposeAsync()
    {
        if (_disposed)
            return;
        _disposed = true;
        try { _logFlushTimer.Dispose(); } catch { }
        await ShutdownAsync().ConfigureAwait(false);
    }

    private void AppendLog(string line)
    {
        string formatted = $"[{DateTime.Now:HH:mm:ss}] {line}";
        LogAppended?.Invoke(formatted);
        _pendingLogs.Enqueue(formatted);
    }

    private void ScheduleLogFlush()
    {
        if (_disposed || _pendingLogs.IsEmpty)
            return;
        if (Interlocked.Exchange(ref _logFlushScheduled, 1) != 0)
            return;

        Dispatcher.UIThread.Post(() =>
        {
            Interlocked.Exchange(ref _logFlushScheduled, 0);
            int added = 0;
            while (added < 256 && _pendingLogs.TryDequeue(out var line))
            {
                LogLines.Add(line);
                added++;
            }
            int excess = LogLines.Count - 1200;
            if (excess > 0)
            {
                for (int i = 0; i < excess; i++)
                    LogLines.RemoveAt(0);
            }
        }, DispatcherPriority.Background);
    }

    private static int FindFreeTcpPort()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        int port = ((IPEndPoint)listener.LocalEndpoint).Port;
        listener.Stop();
        return port;
    }

    private static string ResolveRepoRoot()
    {
        string? envRoot = Environment.GetEnvironmentVariable("VEXALDSP_REPO_ROOT");
        if (!string.IsNullOrWhiteSpace(envRoot) && Directory.Exists(envRoot))
            return Path.GetFullPath(envRoot);

        // Walk upward from AppContext.BaseDirectory and CurrentDirectory to find server.py
        string[] seeds = { AppContext.BaseDirectory, Directory.GetCurrentDirectory() };
        foreach (string seed in seeds)
        {
            var dir = new DirectoryInfo(seed);
            for (int depth = 0; depth < 8 && dir is not null; depth++, dir = dir.Parent)
            {
                string sidecarServer = Path.Combine(dir.FullName, "ai_sidecar", "server.py");
                if (File.Exists(sidecarServer))
                    return dir.FullName;

                string legacyServer = Path.Combine(dir.FullName, "versatile_audio_super_resolution-main", "server.py");
                if (File.Exists(legacyServer))
                    return dir.FullName;

                string directServer = Path.Combine(dir.FullName, "server.py");
                if (File.Exists(directServer))
                    return dir.Parent?.FullName ?? dir.FullName;
            }
        }

        return Directory.GetCurrentDirectory();
    }

    private static string ResolvePythonExecutable(string repoRoot)
    {
        string[] candidates =
        {
            Path.Combine(repoRoot, "venv", "Scripts", "python.exe"),
            Path.Combine(repoRoot, ".venv", "Scripts", "python.exe"),
            Path.Combine(repoRoot, "ai_sidecar", "venv", "Scripts", "python.exe"),
        };
        foreach (string c in candidates)
        {
            if (File.Exists(c))
                return c;
        }
        return "python";
    }

    private static string ResolveServerScript(string repoRoot)
    {
        string[] candidates =
        {
            Path.Combine(repoRoot, "ai_sidecar", "server.py"),
            Path.Combine(repoRoot, "versatile_audio_super_resolution-main", "server.py"),
            Path.Combine(repoRoot, "server.py"),
        };
        foreach (string c in candidates)
        {
            if (File.Exists(c))
                return c;
        }
        throw new FileNotFoundException($"Không tìm thấy server.py trong thư mục dự án: {repoRoot}");
    }

    private static string TryGetExitCode(Process proc)
    {
        try { return proc.ExitCode.ToString(); }
        catch { return "?"; }
    }
}
