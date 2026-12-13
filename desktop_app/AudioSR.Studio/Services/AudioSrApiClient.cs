using System;
using System.IO;
using System.Net.Http;
using System.Net.Http.Json;
using System.Net.WebSockets;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using AudioSR.Studio.Models;

namespace AudioSR.Studio.Services;

public sealed class AudioSrApiClient : IDisposable
{
    private readonly PythonSidecarService _sidecar;
    private readonly HttpClient _http;
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNameCaseInsensitive = true,
    };

    public AudioSrApiClient(PythonSidecarService sidecar)
    {
        _sidecar = sidecar;
        _http = new HttpClient(new SocketsHttpHandler { UseProxy = false })
        {
            Timeout = Timeout.InfiniteTimeSpan,
        };
    }

    private string Url(string path) => $"{_sidecar.BaseUrl}{path}";

    public async Task<HealthStatusDto> GetHealthAsync(CancellationToken ct = default)
    {
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        cts.CancelAfter(TimeSpan.FromSeconds(5));
        var res = await _http.GetFromJsonAsync<HealthStatusDto>(Url("/api/health"), JsonOpts, cts.Token);
        return res ?? new HealthStatusDto();
    }

    public async Task<ClearVramResponse> ClearVramAsync(bool unloadCpu = false, CancellationToken ct = default)
    {
        using var resp = await _http.PostAsync(Url($"/api/clear-vram?unload_cpu={unloadCpu.ToString().ToLowerInvariant()}"), null, ct);
        resp.EnsureSuccessStatusCode();
        var data = await resp.Content.ReadFromJsonAsync<ClearVramResponse>(JsonOpts, ct);
        return data ?? new ClearVramResponse { Success = true };
    }

    public async Task NotifyDisplayChangedAsync(CancellationToken ct = default)
    {
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        cts.CancelAfter(TimeSpan.FromSeconds(35));
        using var resp = await _http.PostAsync(Url("/api/igpu/display-changed"), null, cts.Token);
        resp.EnsureSuccessStatusCode();
    }

    public async Task ResetIgpuAsync(CancellationToken ct = default)
    {
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        cts.CancelAfter(TimeSpan.FromSeconds(35));
        using var resp = await _http.PostAsync(Url("/api/igpu/reset"), null, cts.Token);
        resp.EnsureSuccessStatusCode();
    }

    public async Task<GenreProfilesResponse> GetGenreProfilesAsync(CancellationToken ct = default)
    {
        var res = await _http.GetFromJsonAsync<GenreProfilesResponse>(Url("/api/genre-profiles"), JsonOpts, ct);
        return res ?? new GenreProfilesResponse();
    }

    public async Task<LocalInspectResponse> InspectLocalAsync(string filePath, CancellationToken ct = default)
    {
        using var resp = await _http.PostAsJsonAsync(Url("/api/v2/inspect-local"), new LocalInspectRequest { FilePath = filePath }, JsonOpts, ct);
        await EnsureSuccessWithDetailAsync(resp, ct);
        var data = await resp.Content.ReadFromJsonAsync<LocalInspectResponse>(JsonOpts, ct);
        return data ?? throw new InvalidOperationException("Phản hồi inspect trống.");
    }

    public async Task<LocalUpscaleResponse> UpscaleLocalAsync(LocalUpscaleRequest request, CancellationToken ct = default)
    {
        using var resp = await _http.PostAsJsonAsync(Url("/api/v2/upscale-local"), request, JsonOpts, ct);
        await EnsureSuccessWithDetailAsync(resp, ct);
        var data = await resp.Content.ReadFromJsonAsync<LocalUpscaleResponse>(JsonOpts, ct);
        return data ?? throw new InvalidOperationException("Phản hồi upscale trống.");
    }

    public async Task<LocalMasterResponse> MasterLocalAsync(LocalMasterRequest request, CancellationToken ct = default)
    {
        using var resp = await _http.PostAsJsonAsync(Url("/api/v2/master-local"), request, JsonOpts, ct);
        await EnsureSuccessWithDetailAsync(resp, ct);
        var data = await resp.Content.ReadFromJsonAsync<LocalMasterResponse>(JsonOpts, ct);
        return data ?? throw new InvalidOperationException("Phản hồi mastering trống.");
    }

    public async Task<JsonDocument> InspectHybridLocalAsync(LocalHybridInspectRequest request, CancellationToken ct = default)
    {
        using var resp = await _http.PostAsJsonAsync(Url("/api/v2/inspect-hybrid-local"), request, JsonOpts, ct);
        await EnsureSuccessWithDetailAsync(resp, ct);
        string raw = await resp.Content.ReadAsStringAsync(ct);
        return JsonDocument.Parse(raw);
    }

    public async Task<LocalHybridResponse> HybridLocalAsync(LocalHybridRequest request, CancellationToken ct = default)
    {
        using var resp = await _http.PostAsJsonAsync(Url("/api/v2/hybrid-local"), request, JsonOpts, ct);
        await EnsureSuccessWithDetailAsync(resp, ct);
        var data = await resp.Content.ReadFromJsonAsync<LocalHybridResponse>(JsonOpts, ct);
        return data ?? throw new InvalidOperationException("Phản hồi hybrid trống.");
    }

    public async Task<ClubQcReportDto> AnalyzeClubQcAsync(LocalClubQcRequest request, CancellationToken ct = default)
    {
        using var resp = await _http.PostAsJsonAsync(Url("/api/v2/club-qc-analyze"), request, JsonOpts, ct);
        await EnsureSuccessWithDetailAsync(resp, ct);
        var data = await resp.Content.ReadFromJsonAsync<ClubQcReportDto>(JsonOpts, ct);
        return data ?? throw new InvalidOperationException("Phản hồi Club/Stage QC trống.");
    }

    public async Task<LocalAutoFixQcResponse> AutoFixQcLocalAsync(LocalAutoFixQcRequest request, CancellationToken ct = default)
    {
        using var resp = await _http.PostAsJsonAsync(Url("/api/v2/auto-fix-qc-local"), request, JsonOpts, ct);
        await EnsureSuccessWithDetailAsync(resp, ct);
        var data = await resp.Content.ReadFromJsonAsync<LocalAutoFixQcResponse>(JsonOpts, ct);
        return data ?? throw new InvalidOperationException("Phản hồi Auto-Fix QC trống.");
    }

    // =========================================================================
    // MODULE 2: SAMPLE & STEM EXTRACTOR API
    // =========================================================================

    public async Task<StemModelsResponse> GetStemModelsAsync(CancellationToken ct = default)
    {
        var data = await _http.GetFromJsonAsync<StemModelsResponse>(Url("/api/v2/stems/models"), JsonOpts, ct);
        return data ?? new StemModelsResponse();
    }

    public async Task<StemSeparationResponse> SeparateStemsLocalAsync(LocalStemSeparateRequest request, CancellationToken ct = default)
    {
        using var resp = await _http.PostAsJsonAsync(Url("/api/v2/stems/separate-local"), request, JsonOpts, ct);
        await EnsureSuccessWithDetailAsync(resp, ct);
        var data = await resp.Content.ReadFromJsonAsync<StemSeparationResponse>(JsonOpts, ct);
        return data ?? throw new InvalidOperationException("Phản hồi tách Stem trống.");
    }

    public async Task ListenStemProgressWebSocketAsync(
        string jobId,
        Action<StemChunkProgressEvent> onEvent,
        CancellationToken ct)
    {
        using var ws = new ClientWebSocket();
        ws.Options.Proxy = null;
        var uri = new Uri($"{_sidecar.WebSocketBaseUrl}/ws/stems/{Uri.EscapeDataString(jobId)}");
        try
        {
            await ws.ConnectAsync(uri, ct);
            var buffer = new byte[32 * 1024];
            var sb = new StringBuilder();
            while (ws.State == WebSocketState.Open && !ct.IsCancellationRequested)
            {
                sb.Clear();
                WebSocketReceiveResult result;
                do
                {
                    result = await ws.ReceiveAsync(new ArraySegment<byte>(buffer), ct);
                    if (result.MessageType == WebSocketMessageType.Close)
                        return;
                    sb.Append(Encoding.UTF8.GetString(buffer, 0, result.Count));
                }
                while (!result.EndOfMessage);

                if (sb.Length == 0) continue;
                var ev = JsonSerializer.Deserialize<StemChunkProgressEvent>(sb.ToString(), JsonOpts);
                if (ev is not null)
                {
                    onEvent(ev);
                    if (ev.Type is "completed" or "error")
                        return;
                }
            }
        }
        catch (OperationCanceledException)
        {
        }
        catch
        {
            // HTTP response carries the authoritative completion payload
        }
    }

    public async Task<DetectSlicesResponse> DetectSlicesAsync(DetectSlicesRequest request, CancellationToken ct = default)
    {
        using var resp = await _http.PostAsJsonAsync(Url("/api/v2/stems/detect-slices"), request, JsonOpts, ct);
        await EnsureSuccessWithDetailAsync(resp, ct);
        var data = await resp.Content.ReadFromJsonAsync<DetectSlicesResponse>(JsonOpts, ct);
        return data ?? new DetectSlicesResponse();
    }

    public async Task<ExportSamplesResponse> ExportSamplesAsync(ExportSamplesRequest request, CancellationToken ct = default)
    {
        using var resp = await _http.PostAsJsonAsync(Url("/api/v2/stems/export-samples"), request, JsonOpts, ct);
        await EnsureSuccessWithDetailAsync(resp, ct);
        var data = await resp.Content.ReadFromJsonAsync<ExportSamplesResponse>(JsonOpts, ct);
        return data ?? new ExportSamplesResponse();
    }

    public async Task ListenProgressWebSocketAsync(
        string jobId,
        Action<ProgressTelemetryDto> onTelemetry,
        CancellationToken ct)
    {
        using var ws = new ClientWebSocket();
        ws.Options.Proxy = null;
        var uri = new Uri($"{_sidecar.WebSocketBaseUrl}/ws/progress/{Uri.EscapeDataString(jobId)}");
        try
        {
            await ws.ConnectAsync(uri, ct);
            var buffer = new byte[16 * 1024];
            var sb = new StringBuilder();

            while (ws.State == WebSocketState.Open && !ct.IsCancellationRequested)
            {
                sb.Clear();
                WebSocketReceiveResult result;
                do
                {
                    result = await ws.ReceiveAsync(new ArraySegment<byte>(buffer), ct);
                    if (result.MessageType == WebSocketMessageType.Close)
                        return;
                    sb.Append(Encoding.UTF8.GetString(buffer, 0, result.Count));
                }
                while (!result.EndOfMessage);

                if (sb.Length == 0)
                    continue;

                var dto = JsonSerializer.Deserialize<ProgressTelemetryDto>(sb.ToString(), JsonOpts);
                if (dto is not null)
                {
                    onTelemetry(dto);
                    if (dto.Status is "completed" or "error")
                        return;
                }
            }
        }
        catch (OperationCanceledException)
        {
            // Normal cancellation when job finishes
        }
        catch
        {
            // Fallback polling if WS drops
            await PollProgressFallbackAsync(jobId, onTelemetry, ct);
        }
    }

    private async Task PollProgressFallbackAsync(
        string jobId,
        Action<ProgressTelemetryDto> onTelemetry,
        CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            try
            {
                var dto = await _http.GetFromJsonAsync<ProgressTelemetryDto>(
                    Url($"/api/progress/{Uri.EscapeDataString(jobId)}"), JsonOpts, ct);
                if (dto is not null)
                {
                    onTelemetry(dto);
                    if (dto.Status is "completed" or "error")
                        return;
                }
            }
            catch (OperationCanceledException)
            {
                return;
            }
            catch
            {
                // Transient error
            }

            try { await Task.Delay(250, ct); }
            catch (OperationCanceledException) { return; }
        }
    }

    private static async Task EnsureSuccessWithDetailAsync(HttpResponseMessage resp, CancellationToken ct)
    {
        if (resp.IsSuccessStatusCode)
            return;
        string body = await resp.Content.ReadAsStringAsync(ct);
        try
        {
            using var doc = JsonDocument.Parse(body);
            if (doc.RootElement.TryGetProperty("detail", out var detailProp))
                throw new InvalidOperationException(detailProp.GetString() ?? body);
        }
        catch (JsonException)
        {
        }
        throw new InvalidOperationException($"HTTP {(int)resp.StatusCode}: {body}");
    }

    public void Dispose()
    {
        _http.Dispose();
    }
}
