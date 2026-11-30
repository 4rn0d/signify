import 'package:audioplayers/audioplayers.dart';
import 'package:flutter/foundation.dart';

abstract interface class SoundSettingsController implements Listenable {
  double get musicVolume;
  double get soundEffectsVolume;
  String? get playbackError;

  Future<void> startMusic();
  Future<void> setMusicVolume(double volume);
  void setSoundEffectsVolume(double volume);
}

class AudioSettingsService extends ChangeNotifier
    implements SoundSettingsController {
  AudioSettingsService({AudioPlayer? musicPlayer})
    : _musicPlayer = musicPlayer ?? AudioPlayer();

  static final instance = AudioSettingsService();

  final AudioPlayer _musicPlayer;
  double _musicVolume = 0.35;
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

  @override
  Future<void> startMusic() async {
    if (_musicStarted || _startingMusic) return;
    _startingMusic = true;
    try {
      await _musicPlayer.setReleaseMode(ReleaseMode.loop);
      await _musicPlayer.play(
        AssetSource('Candyland.mp3'),
        volume: _musicVolume,
      );
      await _musicPlayer.setVolume(_musicVolume);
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
      await _musicPlayer.setVolume(_musicVolume);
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

  void _recordPlaybackError(String message, StackTrace stackTrace) {
    _playbackError = message;
    debugPrint('$message\n$stackTrace');
  }
}
