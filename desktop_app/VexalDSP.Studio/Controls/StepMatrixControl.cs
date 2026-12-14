using System;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Media;

namespace VexalDSP.Studio.Controls;

/// <summary>
/// Live DDIM Step Matrix Visualizer showing individual diffusion step cells
/// plus Dual-GPU (RTX CUDA vs Intel UHD iGPU) chunk progress state.
/// </summary>
public sealed class StepMatrixControl : Control
{
    public static readonly StyledProperty<int> CurrentStepProperty =
        AvaloniaProperty.Register<StepMatrixControl, int>(nameof(CurrentStep), 0);

    public static readonly StyledProperty<int> TotalStepsProperty =
        AvaloniaProperty.Register<StepMatrixControl, int>(nameof(TotalSteps), 30);

    public static readonly StyledProperty<bool> IsActiveProperty =
        AvaloniaProperty.Register<StepMatrixControl, bool>(nameof(IsActive), false);

    private static readonly IBrush DoneBrush = new SolidColorBrush(Color.Parse("#7C3AED"));
    private static readonly IBrush ActiveBrush = new SolidColorBrush(Color.Parse("#22C55E"));
    private static readonly IBrush PendingBrush = new SolidColorBrush(Color.Parse("#1E293B"));
    private static readonly Pen CellBorderPen = new(new SolidColorBrush(Color.Parse("#22FFFFFF")), 0.8);

    static StepMatrixControl()
    {
        AffectsRender<StepMatrixControl>(CurrentStepProperty, TotalStepsProperty, IsActiveProperty);
    }

    public int CurrentStep
    {
        get => GetValue(CurrentStepProperty);
        set => SetValue(CurrentStepProperty, value);
    }

    public int TotalSteps
    {
        get => GetValue(TotalStepsProperty);
        set => SetValue(TotalStepsProperty, value);
    }

    public bool IsActive
    {
        get => GetValue(IsActiveProperty);
        set => SetValue(IsActiveProperty, value);
    }

    public override void Render(DrawingContext context)
    {
        double w = Bounds.Width;
        double h = Bounds.Height;
        int total = Math.Clamp(TotalSteps, 5, 100);
        int current = Math.Clamp(CurrentStep, 0, total);
        if (w <= 10 || h <= 6)
            return;

        int cols = total > 60 ? 25 : (total > 30 ? 20 : Math.Min(total, 15));
        int rows = (int)Math.Ceiling(total / (double)cols);
        double gap = total > 60 ? 2.5 : 4.0;
        double cellW = Math.Max(3.0, (w - gap * (cols - 1)) / cols);
        double cellH = Math.Max(4.0, (h - gap * (rows - 1)) / rows);

        for (int i = 0; i < total; i++)
        {
            int r = i / cols;
            int c = i % cols;
            double x = c * (cellW + gap);
            double y = r * (cellH + gap);

            IBrush fill;
            if (i < current)
                fill = DoneBrush;
            else if (IsActive && i == current)
                fill = ActiveBrush;
            else
                fill = PendingBrush;

            context.DrawRectangle(fill, CellBorderPen, new Rect(x, y, cellW, cellH), 3, 3);
        }
    }
}
