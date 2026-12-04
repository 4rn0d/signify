import 'dart:ui';

import 'package:flame/components.dart';
import 'package:flame/events.dart';
import 'package:flame/game.dart';
import 'package:frontend/game/tavern_hover_glow.dart';
import 'package:frontend/services/audio_settings_service.dart';

/// Garen standing in the kitchen; tapping him opens endless practice.
class GarenMapButton extends SpriteComponent
    with TapCallbacks, HoverCallbacks, HasGameReference<FlameGame> {
  GarenMapButton({
    required super.position,
    required super.size,
    required this.label,
    required this.onPressed,
  }) : super(anchor: Anchor.topLeft) {
    // Render like the tilemap: crisp nearest-neighbour pixels, no smoothing.
    paint
      ..isAntiAlias = false
      ..filterQuality = FilterQuality.none;
  }

  static const imagePath = 'Character/Garen.png';

  final String label;
  final VoidCallback onPressed;
  bool _hovered = false;
  bool walkthroughHighlighted = false;

  @override
  Future<void> onLoad() async {
    sprite = Sprite(await game.images.load(imagePath));
    await super.onLoad();
  }

  @override
  void onTapUp(TapUpEvent event) {
    _hovered = false;
    playUiPop();
    onPressed();
  }

  @override
  void onHoverEnter() => _hovered = true;

  @override
  void onHoverExit() => _hovered = false;

  @override
  void render(Canvas canvas) {
    if (_hovered || walkthroughHighlighted) {
      final path = Path()
        ..addRRect(
          RRect.fromRectAndRadius(size.toRect(), const Radius.circular(8)),
        );
      renderTavernHoverGlow(
        canvas,
        path,
        label: label,
        visibleRect: visibleLocalRect(this),
      );
    }
    super.render(canvas);
  }
}
