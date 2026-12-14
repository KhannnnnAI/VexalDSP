using System;
using System.Threading;
using NAudio.CoreAudioApi;
using NAudio.CoreAudioApi.Interfaces;

namespace VexalDSP.Studio.Services;

/// <summary>
/// Watches Windows Core Audio device hot-plug / unplug and Windows default playback endpoint changes
/// via `IMMNotificationClient` so VexalDSP Studio stays synced automatically when headphones/DACs change.
/// </summary>
public sealed class AudioDeviceNotificationWatcher : IMMNotificationClient, IDisposable
{
    private readonly MMDeviceEnumerator? _enumerator;
    private readonly Timer _debounceTimer;
    private readonly object _lock = new();
    private string? _pendingDefaultId;
    private bool _pendingDevicesChanged;
    private bool _disposed;

    public event Action? DevicesChanged;
    public event Action<string>? DefaultRenderDeviceChanged;

    public AudioDeviceNotificationWatcher()
    {
        _debounceTimer = new Timer(OnDebounceTick, null, Timeout.Infinite, Timeout.Infinite);
        try
        {
            _enumerator = new MMDeviceEnumerator();
            _enumerator.RegisterEndpointNotificationCallback(this);
        }
        catch
        {
            _enumerator = null;
        }
    }

    public void OnDeviceStateChanged(string deviceId, DeviceState newState) => Schedule(devicesChanged: true, defaultId: null);
    public void OnDeviceAdded(string pwstrDeviceId) => Schedule(devicesChanged: true, defaultId: null);
    public void OnDeviceRemoved(string deviceId) => Schedule(devicesChanged: true, defaultId: null);
    public void OnPropertyValueChanged(string pwstrDeviceId, PropertyKey key) { }

    public void OnDefaultDeviceChanged(DataFlow flow, Role role, string defaultDeviceId)
    {
        if (flow == DataFlow.Render && role == Role.Multimedia)
            Schedule(devicesChanged: true, defaultId: defaultDeviceId);
    }

    private void Schedule(bool devicesChanged, string? defaultId)
    {
        if (_disposed) return;
        lock (_lock)
        {
            if (devicesChanged) _pendingDevicesChanged = true;
            if (!string.IsNullOrWhiteSpace(defaultId)) _pendingDefaultId = defaultId;
            _debounceTimer.Change(280, Timeout.Infinite);
        }
    }

    private void OnDebounceTick(object? state)
    {
        if (_disposed) return;
        bool fireDev;
        string? defId;
        lock (_lock)
        {
            fireDev = _pendingDevicesChanged;
            defId = _pendingDefaultId;
            _pendingDevicesChanged = false;
            _pendingDefaultId = null;
        }

        if (fireDev)
        {
            try { DevicesChanged?.Invoke(); } catch { }
        }
        if (!string.IsNullOrWhiteSpace(defId))
        {
            try { DefaultRenderDeviceChanged?.Invoke(defId); } catch { }
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try { _debounceTimer.Dispose(); } catch { }
        try { _enumerator?.UnregisterEndpointNotificationCallback(this); } catch { }
        try { _enumerator?.Dispose(); } catch { }
    }
}
