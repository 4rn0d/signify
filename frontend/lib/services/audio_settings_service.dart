import 'dart:async';

import 'package:audioplayers/audioplayers.dart';
import 'package:flutter/foundation.dart';

enum SoundEffect { success, mistake, achievement, uiPop }

void playUiPop() {
  unawaited(AudioSettingsService.instance.playSoundEffect(SoundEffect.uiPop));
}

VoidCallback? withUiPop(
  VoidCallback? callback, {
  SoundSettingsController? settings,
}) {
  if (callback == null) return null;
  final controller = settings ?? AudioSettingsService.instance;

  return () {
    unawaited(controller.playSoundEffect(SoundEffect.uiPop));
    callback();
  };
}

abstract interface class SoundSettingsController implements Listenable {
  double get musicVolume;
  double get soundEffectsVolume;
  String? get playbackError;

  Future<void> startMusic();
  Future<void> setMusicVolume(double volume);
  Future<void> playSoundEffect(SoundEffect effect);
  void setSoundEffectsVolume(double volume);
}

class AudioSettingsService extends ChangeNotifier
    implements SoundSettingsController {
  static const _musicGain = 0.5;

  AudioSettingsService({
    AudioPlayer? musicPlayer,
    AudioPlayer? soundEffectsPlayer,
    AudioPlayer? uiPopPlayer,
  }) : _musicPlayer = musicPlayer ?? AudioPlayer(),
       _soundEffectsPlayer = soundEffectsPlayer ?? AudioPlayer(),
       _uiPopPlayer = uiPopPlayer ?? AudioPlayer();

  static final instance = AudioSettingsService();

  final AudioPlayer _musicPlayer;
  final AudioPlayer _soundEffectsPlayer;
  final AudioPlayer _uiPopPlayer;
  double _musicVolume = 0.5;
  double _soundEffectsVolume = 0.7;
  bool _musicStarted = false;
  bool _startingMusic = false;
  String? _playbackError;

  @override
  double get musicVolume => _musicVolume;

  @override
  double get soundEffectsVolume => _soundEffectsVolume;

  @override
  String? get playbackError => _playbackError;

  double get _effectiveMusicVolume => _musicVolume * _musicGain;

  @override
  Future<void> startMusic() async {
    if (_musicStarted || _startingMusic) return;
    _startingMusic = true;
    try {
      await _musicPlayer.setReleaseMode(ReleaseMode.loop);
      await _musicPlayer.play(
        AssetSource('Candyland.mp3'),
        volume: _effectiveMusicVolume,
      );
      await _musicPlayer.setVolume(_effectiveMusicVolume);
      _musicStarted = true;
      _playbackError = null;
    } catch (error, stackTrace) {
      _recordPlaybackError(
        'Could not start background music: $error',
        stackTrace,
      );
    } finally {
      _startingMusic = false;
      notifyListeners();
    }
  }

  @override
  Future<void> setMusicVolume(double volume) async {
    _musicVolume = volume.clamp(0, 1).toDouble();
    notifyListeners();

    if (!_musicStarted) {
      if (_musicVolume > 0) await startMusic();
      return;
    }

    try {
      await _musicPlayer.setVolume(_effectiveMusicVolume);
      _playbackError = null;
      notifyListeners();
    } catch (error, stackTrace) {
      _recordPlaybackError('Could not change music volume: $error', stackTrace);
    }
  }

  @override
  void setSoundEffectsVolume(double volume) {
    _soundEffectsVolume = volume.clamp(0, 1).toDouble();
    notifyListeners();
  }

  @override
  Future<void> playSoundEffect(SoundEffect effect) async {
    if (_soundEffectsVolume == 0) return;
    try {
      final assetName = switch (effect) {
        SoundEffect.uiPop => 'ui-pop',
        _ => effect.name,
      };
      final player = effect == SoundEffect.uiPop
          ? _uiPopPlayer
          : _soundEffectsPlayer;
      await player.play(
        AssetSource('sfx/$assetName.mp3'),
        volume: _soundEffectsVolume,
      );
      _playbackError = null;
      notifyListeners();
    } catch (error, stackTrace) {
      _recordPlaybackError(
        'Could not play ${effect.name} sound: $error',
        stackTrace,
      );
    }
  }

  void _recordPlaybackError(String message, StackTrace stackTrace) {
    _playbackError = message;
    debugPrint('$message\n$stackTrace');
    notifyListeners();
  }
}
