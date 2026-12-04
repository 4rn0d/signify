import 'dart:ui';

import 'package:flame/components.dart';
import 'package:flame/events.dart';
import 'package:flame/game.dart';
import 'package:frontend/game/gragas_game.dart';
import 'package:frontend/game/tavern_hover_glow.dart';
import 'package:frontend/services/audio_settings_service.dart';

class GragasMapButton extends SpriteAnimationGroupComponent<GragasAnimation>
    with TapCallbacks, HoverCallbacks, HasGameReference<FlameGame> {
  GragasMapButton({
    required super.position,
    required this.label,
    required this.onPressed,
  }) : super(
          size: Vector2.all(48),
          anchor: Anchor.center,
          current: GragasAnimation.idle,
        ) {
    // Render like the tilemap: crisp nearest-neighbour pixels, no smoothing.
    paint
      ..isAntiAlias = false
      ..filterQuality = FilterQuality.none;
  }

  final String label;
  final VoidCallback onPressed;
  bool _hovered = false;
  bool walkthroughHighlighted = false;

  @override
  Future<void> onLoad() async {
    animations = await loadGragasAnimations(game.images);
    await super.onLoad();
  }

  @override
  void onTapUp(TapUpEvent event) {
    _hovered = false;
    playUiPop();
    current = GragasAnimation.throwBarrel;
    animationTicker?.reset();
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
          RRect.fromRectAndRadius(
            size.toRect(),
            const Radius.circular(8),
          ),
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

  @override
  void update(double dt) {
    super.update(dt);
    if (current != GragasAnimation.idle && animationTicker?.done() == true) {
      current = GragasAnimation.idle;
      onPressed();
    }
  }
}
