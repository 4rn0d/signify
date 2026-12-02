import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../theme/app_theme.dart';

/// The Barrel_Large_Empty sprite whose dark middle window fills with purple
/// liquid from the bottom as [value] goes from 0 to 1.
class BarrelProgress extends StatefulWidget {
  const BarrelProgress({
    required this.value,
    this.size = 96,
    this.semanticsValue,
    super.key,
  });

  static const asset = 'assets/images/Props/Barrel_Large_Empty.png';

  /// The sprite colour of the middle window the liquid fills.
  static const windowColor = Color(0xFF4D4439);

  static const liquidColor = TavernPalette.potion;
  static const surfaceColor = TavernPalette.potionLight;

  final double value;
  final double size;
  final String? semanticsValue;

  @override
  State<BarrelProgress> createState() => _BarrelProgressState();
}

class _BarrelProgressState extends State<BarrelProgress> {
  /// Decoded once and shared by every barrel.
  static Future<_BarrelSprite>? _spriteFuture;
  _BarrelSprite? _sprite;

  @override
  void initState() {
    super.initState();
    final future = _spriteFuture ??= _BarrelSprite.load(BarrelProgress.asset);
    future.then(
      (sprite) {
        if (mounted) setState(() => _sprite = sprite);
      },
      onError: (Object error, StackTrace stack) {
        _spriteFuture = null; // allow a retry on the next mount
        FlutterError.reportError(
          FlutterErrorDetails(exception: error, stack: stack),
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final target = widget.value.clamp(0.0, 1.0);
    final sprite = _sprite;
    return Semantics(
      label: 'Progress',
      value: widget.semanticsValue ?? '${(target * 100).round()}%',
      child: SizedBox.square(
        dimension: widget.size,
        child: sprite == null
            ? null
            : TweenAnimationBuilder<double>(
                tween: Tween(end: target),
                duration: const Duration(milliseconds: 600),
                curve: Curves.easeOutCubic,
                builder: (context, fill, _) =>
                    CustomPaint(painter: _BarrelPainter(sprite, fill)),
              ),
      ),
    );
  }
}

/// The decoded sprite plus which of its pixels make up the middle window.
class _BarrelSprite {
  _BarrelSprite(this.image, this.windowRows);

  final ui.Image image;

  /// Sprite rows that contain window pixels, top to bottom, with the x of
  /// each window pixel in that row.
  final List<({int y, List<int> xs})> windowRows;

  static Future<_BarrelSprite> load(String asset) async {
    final data = await rootBundle.load(asset);
    final codec = await ui.instantiateImageCodec(data.buffer.asUint8List());
    final image = (await codec.getNextFrame()).image;
    final bytes = await image.toByteData(format: ui.ImageByteFormat.rawRgba);
    if (bytes == null) throw StateError('Could not read the $asset pixels.');

    const window = BarrelProgress.windowColor;
    final r = (window.r * 255).round();
    final g = (window.g * 255).round();
    final b = (window.b * 255).round();
    final rows = <({int y, List<int> xs})>[];
    for (var y = 0; y < image.height; y++) {
      final xs = <int>[
        for (var x = 0; x < image.width; x++)
          if (_matches(bytes, (y * image.width + x) * 4, r, g, b)) x,
      ];
      if (xs.isNotEmpty) rows.add((y: y, xs: xs));
    }
    if (rows.isEmpty) {
      throw StateError('$asset has no ${window.toARGB32()} window pixels.');
    }
    return _BarrelSprite(image, rows);
  }

  static bool _matches(ByteData bytes, int i, int r, int g, int b) =>
      bytes.getUint8(i + 3) != 0 &&
      bytes.getUint8(i) == r &&
      bytes.getUint8(i + 1) == g &&
      bytes.getUint8(i + 2) == b;
}

class _BarrelPainter extends CustomPainter {
  _BarrelPainter(this.sprite, this.fill);

  final _BarrelSprite sprite;
  final double fill;

  @override
  void paint(Canvas canvas, Size size) {
    final image = sprite.image;
    final pixel = size.width / image.width;

    canvas.drawImageRect(
      image,
      Rect.fromLTWH(0, 0, image.width.toDouble(), image.height.toDouble()),
      Offset.zero & size,
      Paint()..filterQuality = FilterQuality.none,
    );

    // Fill whole window rows from the bottom up so it stays pixel-art crisp.
    final rows = sprite.windowRows;
    final filled = (fill * rows.length).round();
    final firstFilled = rows.length - filled;
    final liquid = Paint()..color = BarrelProgress.liquidColor;
    final surface = Paint()..color = BarrelProgress.surfaceColor;
    for (var i = firstFilled; i < rows.length; i++) {
      final row = rows[i];
      final paint = i == firstFilled && filled < rows.length ? surface : liquid;
      for (final x in row.xs) {
        canvas.drawRect(
          Rect.fromLTWH(x * pixel, row.y * pixel, pixel, pixel),
          paint,
        );
      }
    }
  }

  @override
  bool shouldRepaint(_BarrelPainter oldDelegate) =>
      oldDelegate.fill != fill || oldDelegate.sprite != sprite;
}
