using System;
using System.Threading.Tasks;
using Avalonia;
using Avalonia.Controls.ApplicationLifetimes;
using Avalonia.Markup.Xaml;
using VexalDSP.Studio.ViewModels;
using VexalDSP.Studio.Views;

namespace VexalDSP.Studio;

public partial class App : Application
{
    private MainWindowViewModel? _mainVm;

    public override void Initialize()
    {
        AvaloniaXamlLoader.Load(this);
    }

    public override void OnFrameworkInitializationCompleted()
    {
        if (ApplicationLifetime is IClassicDesktopStyleApplicationLifetime desktop)
        {
            _mainVm = new MainWindowViewModel();
            var win = new MainWindow
            {
                DataContext = _mainVm,
            };
            desktop.ShutdownMode = Avalonia.Controls.ShutdownMode.OnMainWindowClose;
            desktop.MainWindow = win;

            void CleanupAll()
            {
                try
                {
                    _mainVm?.DisposeSync();
                }
                catch
                {
                    // Best-effort guaranteed sidecar cleanup
                }
            }

            win.Closed += (_, _) => CleanupAll();
            desktop.ShutdownRequested += (_, _) => CleanupAll();
            desktop.Exit += (_, _) => CleanupAll();
            AppDomain.CurrentDomain.ProcessExit += (_, _) => CleanupAll();
            AppDomain.CurrentDomain.UnhandledException += (_, _) => CleanupAll();

            // Kick off sidecar startup asynchronously right after window is ready
            _ = _mainVm.InitializeAsync();
        }

        base.OnFrameworkInitializationCompleted();
    }
}
