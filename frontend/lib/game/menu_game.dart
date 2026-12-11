import 'dart:async';
import 'dart:math' as math;
import 'dart:ui';

import 'package:flame/components.dart';
import 'package:flame/events.dart';
import 'package:flame/game.dart';
import 'package:frontend/theme/app_theme.dart';
import 'package:frontend/game/menu_map.dart';

import '../services/audio_settings_service.dart';

class MenuGame extends FlameGame with DragCallbacks {
  MenuGame({
    required VoidCallback onGragasPressed,
    required VoidCallback onQuestsPressed,
    required VoidCallback onLeaderboardPressed,
    required VoidCallback onProfilePressed,
    required VoidCallback onGarenPressed,
    required VoidCallback onCookbookPressed,
  }) {
    menu = Menu(
      onGarenPressed: () {
        if (onWalkthroughDestinationSelected?.call('garen') ?? true) {
          onGarenPressed();
        }
      },
      onCookbookPressed: () {
        if (onWalkthroughDestinationSelected?.call('cookbook') ?? true) {
          onCookbookPressed();
        }
      },
      onGragasPressed: () {
        if (onWalkthroughDestinationSelected?.call('gragas') ?? true) {
          onGragasPressed();
        }
      },
      onQuestsPressed: () {
        if (onWalkthroughDestinationSelected?.call('quests') ?? true) {
          onQuestsPressed();
        }
      },
      onLeaderboardPressed: () {
        if (onWalkthroughDestinationSelected?.call('leaderboard') ?? true) {
          onLeaderboardPressed();
        }
      },
      onProfilePressed: () {
        if (onWalkthroughDestinationSelected?.call('profile') ?? true) {
          onProfilePressed();
        }
      },
      onToKitchenPressed: () {
        if (onWalkthroughDestinationSelected?.call('kitchen') ?? true) {
          _toggleKitchen();
        }
      },
      onRoomPositionsLoaded: _setRoomPositions,
    );
  }

  static const _lobbyRoom = 'entrance_room';
  static const _kitchenRoom = 'kitchen_room';
  // The main hall is 672x336 world units; fit it exactly.
  static const _roomViewWidth = 672.0;
  static const _roomViewHeight = 336.0;
  static const _swipeThreshold = 48.0;
  static const _roomTransitionDuration = 0.35;

  late final CameraComponent cam;
  bool _cameraInitialized = false;
  late final Menu menu;
  bool Function(String destination)? onWalkthroughDestinationSelected;
  Map<String, Vector2> _roomPositions = {};
  String _currentRoom = _lobbyRoom;
  String _walkthroughRoom = _lobbyRoom;
  Vector2? _dragStartPosition;
  bool _swipeHandled = false;
  Vector2? _transitionStart;
  Vector2? _transitionEnd;
  double _transitionElapsed = 0;

  @override
  Color backgroundColor() => TavernPalette.canvas;

  @override
  FutureOr<void> onLoad() {
    unawaited(AudioSettingsService.instance.startMusic());
    cam = CameraComponent(world: menu);

    cam.viewfinder.anchor = Anchor.center;
    final canvasSize = size;
    cam.viewfinder.zoom = _zoomFor(canvasSize);

    addAll([cam, menu]);
    _cameraInitialized = true;
    return super.onLoad();
  }

  @override
  void onGameResize(Vector2 size) {
    super.onGameResize(size);
    if (_cameraInitialized) {
      cam.viewfinder.zoom = _zoomFor(size);
      cam.viewfinder.position = _pixelAlignedPosition(
        cam.viewfinder.position,
        size,
      );
    }
  }

  @override
  void update(double dt) {
    super.update(dt);
    final start = _transitionStart;
    final end = _transitionEnd;
    if (start == null || end == null) return;

    _transitionElapsed += dt;
    final progress = (_transitionElapsed / _roomTransitionDuration)
        .clamp(0.0, 1.0)
        .toDouble();
    final easedProgress = progress * (2 - progress);
    // Viewfinder.position returns a copy, so it must be assigned, not mutated.
    cam.viewfinder.position = _pixelAlignedPosition(
      start + (end - start) * easedProgress,
      size,
    );

    if (progress >= 1) {
      _transitionStart = null;
      _transitionEnd = null;
    }
  }

  @override
  void onDragStart(DragStartEvent event) {
    super.onDragStart(event);
    _dragStartPosition = event.canvasPosition.clone();
    _swipeHandled = false;
  }

  @override
  void onDragUpdate(DragUpdateEvent event) {
    if (_swipeHandled || _transitionStart != null) return;

    final start = _dragStartPosition;
    if (start == null) return;
    final displacement = event.canvasEndPosition - start;
    if (displacement.x.abs() < _swipeThreshold ||
        displacement.x.abs() < displacement.y.abs() * 1.3) {
      return;
    }

    _swipeHandled = true;
    _navigateHorizontally(displacement.x);
  }

  @override
  void onDragEnd(DragEndEvent event) {
    super.onDragEnd(event);
    _dragStartPosition = null;
  }

  void _setRoomPositions(Map<String, Vector2> positions) {
    if (!positions.containsKey(_kitchenRoom)) {
      throw StateError('The Positions layer must define $_kitchenRoom.');
    }
    _roomPositions = positions;
    _currentRoom = _walkthroughRoom;
    cam.viewfinder.position = _pixelAlignedPosition(
      positions[_currentRoom]!,
      size,
    );
  }

  void setWalkthroughTarget(String? target) {
    menu.setWalkthroughTarget(target);
  }

  void showWalkthroughRoom({required bool kitchen}) {
    final room = kitchen ? _kitchenRoom : _lobbyRoom;
    _walkthroughRoom = room;
    _currentRoom = room;
    _transitionStart = null;
    _transitionEnd = null;
    _transitionElapsed = 0;
    final position = _roomPositions[room];
    if (position != null) {
      cam.viewfinder.position = _pixelAlignedPosition(position, size);
    }
    menu.kitchenDoor?.label = kitchen ? 'Lobby' : 'Kitchen';
  }

  /// The kitchen door goes lobby -> kitchen, and kitchen -> back to the lobby.
  void _toggleKitchen() {
    if (_transitionStart != null) return;
    final inKitchen = _currentRoom == _kitchenRoom;
    _walkthroughRoom = inKitchen ? _lobbyRoom : _kitchenRoom;
    _moveToRoom(_walkthroughRoom);
    menu.kitchenDoor?.label = inKitchen ? 'Kitchen' : 'Lobby';
  }

  void _navigateHorizontally(double swipeDeltaX) {
    // The kitchen is reached through its door, not by swiping.
    if (_currentRoom == _kitchenRoom) return;
    final currentPosition = _roomPositions[_currentRoom];
    if (currentPosition == null) return;

    // Swiping right reveals the room to the left, like a horizontal pager.
    final targetXDirection = swipeDeltaX > 0 ? -1 : 1;
    final candidates =
        _roomPositions.entries.where((entry) {
          final dx = entry.value.x - currentPosition.x;
          return entry.key != _currentRoom &&
              entry.key != _kitchenRoom &&
              dx * targetXDirection > 0;
        }).toList()..sort((a, b) {
          final distanceA = (a.value.x - currentPosition.x).abs();
          final distanceB = (b.value.x - currentPosition.x).abs();
          return distanceA.compareTo(distanceB);
        });

    if (candidates.isEmpty) return;
    _moveToRoom(candidates.first.key);
  }

  void _moveToRoom(String room) {
    final target = _roomPositions[room];
    if (target == null) return;
    _currentRoom = room;
    _transitionStart = cam.viewfinder.position.clone();
    _transitionEnd = _pixelAlignedPosition(target, size);
    _transitionElapsed = 0;
  }

  double _zoomFor(Vector2 canvasSize) {
    if (canvasSize.x <= 0 || canvasSize.y <= 0) {
      return 1;
    }
    // Fit the whole room on both axes so it is never cropped; the camera is
    // centred on the room, so the leftover space is equal on opposite sides.
    // The zoom is deliberately not snapped to whole physical pixels per texel:
    // that left large margins on many screens. With nearest-neighbour
    // filtering this means some texels are 1px wider than others.
    return math.min(
      canvasSize.x / _roomViewWidth,
      canvasSize.y / _roomViewHeight,
    );
  }

  Vector2 _pixelAlignedPosition(Vector2 position, Vector2 canvasSize) {
    final pixelsPerWorldUnit = cam.viewfinder.zoom * _devicePixelRatio;
    final centerX = canvasSize.x * _devicePixelRatio / 2;
    final centerY = canvasSize.y * _devicePixelRatio / 2;

    return Vector2(
      (centerX - (centerX - position.x * pixelsPerWorldUnit).round()) /
          pixelsPerWorldUnit,
      (centerY - (centerY - position.y * pixelsPerWorldUnit).round()) /
          pixelsPerWorldUnit,
    );
  }

  double get _devicePixelRatio {
    final views = PlatformDispatcher.instance.views;
    return views.isEmpty ? 1 : views.first.devicePixelRatio;
  }
}
