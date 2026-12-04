import 'dart:ui';

import 'package:flame/components.dart';
import 'package:flame/events.dart';
import 'package:flame/game.dart';
import 'package:frontend/game/tavern_hover_glow.dart';
import 'package:frontend/services/audio_settings_service.dart';

class CookbookMapButton extends SpriteComponent
    with TapCallbacks, HoverCallbacks, HasGameReference<FlameGame> {
  CookbookMapButton({
    required super.position,
    required super.size,
    required this.label,
    required this.onPressed,
  }) : super(anchor: Anchor.topLeft) {
    paint
      ..isAntiAlias = false
      ..filterQuality = FilterQuality.none;
  }

  final String label;
  final VoidCallback onPressed;
  bool walkthroughHighlighted = false;
  bool _hovered = false;

  @override
  Future<void> onLoad() async {
    sprite = Sprite(await game.images.load('Props/cookbook.png'));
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
          RRect.fromRectAndRadius(size.toRect(), const Radius.circular(5)),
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
