import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../theme/app_theme.dart';

/// The app's horizontal progress bar: a dark tube filling with purple liquid.
///
/// The front of the liquid is a wavy surface. Whenever [value] changes the
/// liquid sloshes, bubbles drift up and the shine ripples, then it all
/// settles (no animation runs while the value is unchanged).
class LiquidProgressBar extends StatefulWidget {
  const LiquidProgressBar({
    required this.value,
    this.initialValue = 0,
    this.height = 12,
    this.semanticsLabel,
    super.key,
  });

  final double value;

  /// Level the liquid starts from when the bar first appears, so it can
  /// visibly fill (or drain) from a previous value to [value].
  final double initialValue;
  final double height;
  final String? semanticsLabel;

  @override
  State<LiquidProgressBar> createState() => _LiquidProgressBarState();
}

class _LiquidProgressBarState extends State<LiquidProgressBar>
    with TickerProviderStateMixin {
  late final _level = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 900),
  );
  late final _slosh = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 2600),
  );
  late Animation<double> _fill;

  double get _target =>
      widget.value.isFinite ? widget.value.clamp(0.0, 1.0) : 0.0;

  @override
  void initState() {
    super.initState();
    final start = widget.initialValue.isFinite
        ? widget.initialValue.clamp(0.0, 1.0)
        : 0.0;
    _fill = Tween<double>(
      begin: start,
      end: _target,
    ).animate(CurvedAnimation(parent: _level, curve: Curves.easeOutCubic));
    if (_target != start) {
      _level.forward();
      _slosh.forward();
    } else {
      _level.value = 1;
    }
  }

  @override
  void didUpdateWidget(covariant LiquidProgressBar oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.value == widget.value) return;
    _fill = Tween<double>(
      begin: _fill.value,
      end: _target,
    ).animate(CurvedAnimation(parent: _level, curve: Curves.easeOutCubic));
    _level.forward(from: 0);
    _slosh.forward(from: 0);
  }

  @override
  void dispose() {
    _level.dispose();
    _slosh.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Semantics(
      label: widget.semanticsLabel ?? 'Progress',
      value: '${(_target * 100).round()}%',
      child: SizedBox(
        height: widget.height,
        width: double.infinity,
        child: AnimatedBuilder(
          animation: Listenable.merge([_level, _slosh]),
          builder: (context, _) => CustomPaint(
            painter: LiquidProgressPainter(
              fill: _fill.value,
              slosh: _slosh.isAnimating ? _slosh.value : 1,
            ),
          ),
        ),
      ),
    );
  }
}

class LiquidProgressPainter extends CustomPainter {
  LiquidProgressPainter({required this.fill, required this.slosh});

  /// How full the tube is, 0–1.
  final double fill;

  /// Progress of the slosh after a change, 0 (just changed) → 1 (settled).
  final double slosh;

  @override
  void paint(Canvas canvas, Size size) {
    final w = size.width;
    final h = size.height;
    final tube = RRect.fromRectAndRadius(
      Offset.zero & size,
      Radius.circular(h / 2),
    );

    // Slosh energy fades out; the phase keeps the waves travelling.
    final energy = math.pow(1 - slosh, 2).toDouble();
    final phase = slosh * math.pi * 2 * 5;

    // Tube: dark, slightly darker at the top for an inset look.
    canvas.drawRRect(
      tube,
      Paint()
        ..shader = const LinearGradient(
          begin: Alignment.topCenter,
          end: Alignment.bottomCenter,
          colors: [Color(0xFF3A332B), TavernPalette.potionTrack],
        ).createShader(Offset.zero & size),
    );

    final fillWidth = w * fill;
    if (fillWidth > 0.5) {
      canvas.save();
      canvas.clipRRect(tube);

      final liquid = _liquidPath(size, fillWidth, energy, phase);
      canvas.drawPath(
        liquid,
        Paint()
          ..shader = const LinearGradient(
            begin: Alignment.topCenter,
            end: Alignment.bottomCenter,
            colors: [
              TavernPalette.potionLight,
              TavernPalette.potion,
              TavernPalette.potionDark,
            ],
            stops: [0, 0.4, 1],
          ).createShader(Offset.zero & size),
      );

      canvas.save();
      canvas.clipPath(liquid);
      _paintDepth(canvas, size);
      _paintShine(canvas, size, fillWidth, energy, phase);
      _paintBubbles(canvas, size, fillWidth, energy);
      canvas.restore();

      // Bright film along the wavy front surface.
      if (fill < 1) {
        canvas.drawPath(
          _frontEdge(size, fillWidth, energy, phase),
          Paint()
            ..color = TavernPalette.potionLight.withValues(alpha: 0.85)
            ..style = PaintingStyle.stroke
            ..strokeWidth = math.max(1, h * 0.1)
            ..strokeCap = StrokeCap.round,
        );
      }
      canvas.restore();
    }

    // Thin rim around the tube.
    canvas.drawRRect(
      tube.deflate(0.5),
      Paint()
        ..color = TavernPalette.ink.withValues(alpha: 0.6)
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1,
    );
  }

  /// x offset of the front surface at height [y]: a gentle resting ripple
  /// plus a decaying slosh.
  double _frontOffset(double y, double h, double energy, double phase) {
    final t = y / h;
    final rest = math.sin(t * math.pi * 2 + 0.6) * h * 0.12;
    final wave = math.sin(t * math.pi * 1.5 + phase) * h * 0.4 * energy;
    return rest + wave;
  }

  Path _frontEdge(Size size, double fillWidth, double energy, double phase) {
    final h = size.height;
    final path = Path();
    const steps = 24;
    for (var i = 0; i <= steps; i++) {
      final y = h * i / steps;
      final x = fillWidth + _frontOffset(y, h, energy, phase);
      i == 0 ? path.moveTo(x, y) : path.lineTo(x, y);
    }
    return path;
  }

  Path _liquidPath(Size size, double fillWidth, double energy, double phase) {
    final h = size.height;
    final path = Path()..moveTo(0, 0);
    if (fill >= 1) {
      return path..addRect(Offset.zero & size);
    }
    const steps = 24;
    for (var i = 0; i <= steps; i++) {
      final y = h * i / steps;
      path.lineTo(fillWidth + _frontOffset(y, h, energy, phase), y);
    }
    return path
      ..lineTo(0, h)
      ..close();
  }

  /// A darker band near the bottom so the liquid looks deep and rounded.
  void _paintDepth(Canvas canvas, Size size) {
    final h = size.height;
    final band = Rect.fromLTWH(0, h * 0.6, size.width, h * 0.4);
    canvas.drawRect(
      band,
      Paint()
        ..shader = LinearGradient(
          begin: Alignment.topCenter,
          end: Alignment.bottomCenter,
          colors: [
            TavernPalette.potionDark.withValues(alpha: 0),
            TavernPalette.potionDark.withValues(alpha: 0.6),
          ],
        ).createShader(band),
    );
  }

  /// Rippling highlight along the top of the liquid.
  void _paintShine(
    Canvas canvas,
    Size size,
    double fillWidth,
    double energy,
    double phase,
  ) {
    final h = size.height;
    final shine = Path();
    final start = h * 0.4;
    final end = fillWidth - h * 0.6;
    if (end <= start) return;
    final wavelength = h * 2.2;
    for (var x = start; x <= end; x += 2) {
      final y =
          h * 0.26 +
          math.sin(x / wavelength * math.pi * 2 - phase) *
              h *
              (0.03 + 0.08 * energy);
      x == start ? shine.moveTo(x, y) : shine.lineTo(x, y);
    }
    canvas.drawPath(
      shine,
      Paint()
        ..color = Colors.white.withValues(alpha: 0.4)
        ..style = PaintingStyle.stroke
        ..strokeWidth = math.max(1.5, h * 0.16)
        ..strokeCap = StrokeCap.round,
    );
  }

  /// Bubbles that drift upward while the liquid is moving.
  void _paintBubbles(
    Canvas canvas,
    Size size,
    double fillWidth,
    double energy,
  ) {
    final w = size.width;
    final h = size.height;
    final bubble = Paint()
      ..color = TavernPalette.potionLight.withValues(alpha: 0.75);
    final ring = Paint()
      ..color = Colors.white.withValues(alpha: 0.35)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 0.8;
    for (final (x, y, r, speed) in const [
      (0.12, 0.7, 0.09, 1.0),
      (0.27, 0.8, 0.06, 1.4),
      (0.43, 0.65, 0.08, 0.8),
      (0.58, 0.78, 0.05, 1.2),
      (0.74, 0.7, 0.07, 0.9),
      (0.9, 0.82, 0.05, 1.3),
    ]) {
      final cx = w * x;
      if (cx > fillWidth - h * 0.8) continue;
      // Rise while sloshing, wrapping back to the bottom.
      final rise = (1 - energy) * speed * 0.6;
      final cy = h * (0.25 + ((y - 0.25 - rise) % 0.65));
      final radius = h * r;
      canvas.drawCircle(Offset(cx, cy), radius, bubble);
      canvas.drawCircle(Offset(cx, cy), radius, ring);
    }
  }

  @override
  bool shouldRepaint(LiquidProgressPainter oldDelegate) =>
      oldDelegate.fill != fill || oldDelegate.slosh != slosh;
}
