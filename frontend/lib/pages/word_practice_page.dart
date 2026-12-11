import 'dart:async';

import 'package:camera/camera.dart';
import 'package:camera_macos/camera_macos.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

import '../exercises/exercise_widgets.dart';
import '../models/sign_videos.dart';
import '../models/sign_words.dart';
import '../services/audio_settings_service.dart';
import '../services/capture_cleanup.dart';
import '../services/word_recognizer.dart';
import '../widgets/camera_preview_panel.dart';
import '../widgets/sign_video_panel.dart';

enum _Phase { idle, countdown, recording, analyzing, result }

/// Practice whole-word signs: record one sign, the sign server names it.
///
/// Unlike letters, which are checked frame by frame, a word is a movement: the
/// page records [WordRecognizer.recordDuration] of video and sends it whole.
class WordPracticePage extends StatefulWidget {
  const WordPracticePage({
    required this.words,
    this.startIndex = 0,
    this.recognizer,
    this.embedVideo,
    super.key,
  }) : assert(words.length > 0);

  final List<SignWord> words;
  final int startIndex;

  /// For tests; a real [WordRecognizer] otherwise.
  final WordRecognizer? recognizer;

  /// For tests: false shows the reference video as a link (SignVideoPanel).
  final bool? embedVideo;

  @override
  State<WordPracticePage> createState() => _WordPracticePageState();
}

class _WordPracticePageState extends State<WordPracticePage>
    with WidgetsBindingObserver, SingleTickerProviderStateMixin {
  static const _countdownSeconds = 3;

  late final WordRecognizer _recognizer = widget.recognizer ?? WordRecognizer();
  late final AnimationController _recordProgress = AnimationController(
    vsync: this,
    duration: WordRecognizer.recordDuration,
  );

  CameraController? _cameraController;
  CameraMacOSController? _macOSCameraController;
  bool _cameraEnabled = false;
  bool _cameraLoading = false;
  String? _cameraError;

  late int _index = widget.startIndex.clamp(0, widget.words.length - 1);
  _Phase _phase = _Phase.idle;
  int _countdown = _countdownSeconds;
  Timer? _countdownTimer;

  /// Bumped whenever an attempt is abandoned (camera closed, word changed),
  /// so a recording or an answer still in flight is ignored.
  int _attempt = 0;

  WordPrediction? _prediction;
  String? _error;

  SignWord get _word => widget.words[_index];

  bool get _isMacOS => !kIsWeb && defaultTargetPlatform == TargetPlatform.macOS;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) unawaited(_openCamera());
    });
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _attempt++;
    _countdownTimer?.cancel();
    _recordProgress.dispose();
    if (widget.recognizer == null) _recognizer.close();
    _cameraController?.dispose();
    unawaited(_macOSCameraController?.destroy());
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.inactive ||
        state == AppLifecycleState.paused) {
      unawaited(_closeCamera());
    }
  }

  // ---- Camera ------------------------------------------------------------

  Future<void> _openCamera() async {
    if (_cameraLoading || _cameraEnabled) return;
    setState(() {
      _cameraLoading = true;
      _cameraError = null;
    });

    if (_isMacOS) {
      // CameraMacOSView creates its controller once on screen.
      setState(() {
        _cameraEnabled = true;
        _cameraLoading = false;
      });
      return;
    }
    if (!kIsWeb &&
        defaultTargetPlatform != TargetPlatform.android &&
        defaultTargetPlatform != TargetPlatform.iOS &&
        defaultTargetPlatform != TargetPlatform.windows) {
      setState(() {
        _cameraLoading = false;
        _cameraError = 'Camera recording is not supported on this platform.';
      });
      return;
    }

    CameraController? controller;
    try {
      final cameras = await availableCameras();
      if (cameras.isEmpty) {
        throw CameraException(
          'NoCameraAvailable',
          'No camera was found on this device.',
        );
      }
      final camera = cameras.firstWhere(
        (camera) => camera.lensDirection == CameraLensDirection.front,
        orElse: () => cameras.first,
      );
      controller = CameraController(
        camera,
        ResolutionPreset.medium,
        enableAudio: false,
      );
      await controller.initialize();
      if (!mounted) {
        await controller.dispose();
        return;
      }
      setState(() {
        _cameraController = controller;
        _cameraEnabled = true;
        _cameraLoading = false;
      });
    } on CameraException catch (error) {
      await controller?.dispose();
      if (!mounted) return;
      setState(() {
        _cameraLoading = false;
        _cameraEnabled = false;
        _cameraError = switch (error.code) {
          'CameraAccessDenied' ||
          'CameraAccessDeniedWithoutPrompt' ||
          'CameraAccessRestricted' =>
            'Camera access is unavailable. Check your device permissions.',
          _ =>
            error.description ?? 'Could not open the camera (${error.code}).',
        };
      });
    } catch (error) {
      await controller?.dispose();
      if (!mounted) return;
      setState(() {
        _cameraLoading = false;
        _cameraEnabled = false;
        _cameraError = 'Could not open the camera: $error';
      });
    }
  }

  Future<void> _closeCamera() async {
    final cameraController = _cameraController;
    final macOSCameraController = _macOSCameraController;
    _abandonAttempt();
    if (mounted) {
      setState(() {
        _cameraEnabled = false;
        _cameraLoading = false;
        _cameraController = null;
        _macOSCameraController = null;
        _cameraError = null;
      });
    }
    await cameraController?.dispose();
    await macOSCameraController?.destroy();
  }

  void _onMacOSCameraInitialized(CameraMacOSController controller) {
    if (!mounted || !_cameraEnabled) {
      unawaited(controller.destroy());
      return;
    }
    setState(() => _macOSCameraController = controller);
  }

  bool get _cameraReady =>
      _macOSCameraController != null ||
      (_cameraController?.value.isInitialized ?? false);

  // ---- Attempt -----------------------------------------------------------

  void _abandonAttempt() {
    _attempt++;
    _countdownTimer?.cancel();
    _countdownTimer = null;
    _recordProgress.reset();
    if (mounted && _phase != _Phase.result) {
      setState(() => _phase = _Phase.idle);
    }
  }

  void _startCountdown() {
    if (!_cameraReady || _phase == _Phase.countdown) return;
    final attempt = ++_attempt;
    setState(() {
      _phase = _Phase.countdown;
      _countdown = _countdownSeconds;
      _prediction = null;
      _error = null;
    });
    _countdownTimer = Timer.periodic(const Duration(seconds: 1), (timer) {
      if (!mounted || attempt != _attempt) {
        timer.cancel();
        return;
      }
      if (_countdown > 1) {
        setState(() => _countdown--);
      } else {
        timer.cancel();
        unawaited(_recordAndRecognize(attempt));
      }
    });
  }

  Future<void> _recordAndRecognize(int attempt) async {
    setState(() => _phase = _Phase.recording);
    final Uint8List? video;
    try {
      video = await _record(attempt);
    } catch (error) {
      _showFailure(attempt, 'Could not record the video: $error');
      return;
    }
    if (!mounted || attempt != _attempt) return;
    if (video == null || video.isEmpty) {
      _showFailure(attempt, 'The camera returned an empty video.');
      return;
    }

    setState(() => _phase = _Phase.analyzing);
    try {
      final roundTrip = Stopwatch()..start();
      final prediction = await _recognizer.recognize(video);
      if (kDebugMode) {
        debugPrint(
          '[word timing] upload+server ${roundTrip.elapsedMilliseconds} ms '
          '(${(video.length / 1e6).toStringAsFixed(2)} MB, '
          '${prediction.frames} frames, server processing '
          '${prediction.processingSeconds ?? '-'} s)',
        );
      }
      if (!mounted || attempt != _attempt) return;
      final correct = prediction.personFound && _word.matches(prediction.gloss);
      unawaited(
        AudioSettingsService.instance.playSoundEffect(
          correct ? SoundEffect.success : SoundEffect.mistake,
        ),
      );
      setState(() {
        _prediction = prediction;
        _phase = _Phase.result;
      });
    } on WordServerException catch (error) {
      _showFailure(attempt, error.message);
    }
  }

  /// Records [WordRecognizer.recordDuration] of video and returns its bytes.
  Future<Uint8List?> _record(int attempt) async {
    final macOS = _macOSCameraController;
    if (macOS != null) {
      await macOS.recordVideo(enableAudio: false);
      _recordProgress.forward(from: 0);
      await Future<void>.delayed(WordRecognizer.recordDuration);
      final file = await macOS.stopRecording();
      return file?.bytes;
    }

    final controller = _cameraController;
    if (controller == null || !controller.value.isInitialized) return null;
    final timer = Stopwatch()..start();
    await controller.startVideoRecording();
    final started = timer.elapsedMilliseconds;
    _recordProgress.forward(from: 0);
    await Future<void>.delayed(WordRecognizer.recordDuration);
    // Stop even if the attempt was abandoned meanwhile, unless the camera was
    // closed, which already ended the recording.
    if (!controller.value.isRecordingVideo) return null;
    timer.reset();
    final file = await controller.stopVideoRecording();
    final stopped = timer.elapsedMilliseconds;
    try {
      timer.reset();
      final bytes = attempt == _attempt ? await file.readAsBytes() : null;
      if (kDebugMode) {
        debugPrint(
          '[word timing] start recording $started ms, stop $stopped ms, '
          'read file ${timer.elapsedMilliseconds} ms',
        );
      }
      return bytes;
    } finally {
      unawaited(deleteCapture(file.path));
    }
  }

  void _showFailure(int attempt, String message) {
    if (!mounted || attempt != _attempt) return;
    _recordProgress.reset();
    setState(() {
      _error = message;
      _phase = _Phase.idle;
    });
  }

  void _goTo(int index) {
    _abandonAttempt();
    setState(() {
      _index = index % widget.words.length;
      _phase = _Phase.idle;
      _prediction = null;
      _error = null;
    });
  }

  // ---- UI ----------------------------------------------------------------

  @override
  Widget build(BuildContext context) {
    final textTheme = Theme.of(context).textTheme;
    final busy =
        _phase == _Phase.countdown ||
        _phase == _Phase.recording ||
        _phase == _Phase.analyzing;

    final cameraToggle = Tooltip(
      message: _cameraEnabled ? 'Close camera' : 'Open camera',
      child: IconButton.filledTonal(
        onPressed: withUiPop(
          _cameraLoading
              ? null
              : () =>
                    unawaited(_cameraEnabled ? _closeCamera() : _openCamera()),
        ),
        icon: Icon(
          _cameraEnabled ? Icons.close_rounded : Icons.videocam_rounded,
        ),
      ),
    );

    return Scaffold(
      appBar: AppBar(
        title: Text('Word ${_index + 1} of ${widget.words.length}'),
      ),
      body: SafeArea(
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 960),
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  _buildTarget(context),
                  const SizedBox(height: 16),
                  Expanded(
                    child: Stack(
                      children: [
                        Positioned.fill(
                          child: CameraPreviewPanel(
                            isMacOS: _isMacOS && _cameraEnabled,
                            controller: _cameraController,
                            isLoading: _cameraLoading,
                            error: _cameraError,
                            isBlank:
                                !_cameraEnabled &&
                                !_cameraLoading &&
                                _cameraError == null,
                            onMacOSCameraInitialized: _onMacOSCameraInitialized,
                            topRightAction: busy ? null : cameraToggle,
                            macOSMode: CameraMacOSMode.video,
                          ),
                        ),
                        if (_phase == _Phase.countdown)
                          Center(
                            child: Text(
                              '$_countdown',
                              style: textTheme.displayLarge?.copyWith(
                                color: Colors.white,
                                fontWeight: FontWeight.bold,
                                shadows: const [
                                  Shadow(blurRadius: 12, color: Colors.black),
                                ],
                              ),
                            ),
                          ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 12),
                  _buildStatus(context),
                  const SizedBox(height: 12),
                  _buildActions(busy),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  /// The word to sign, with its reference video beside it on wide screens
  /// and under it on narrow ones.
  Widget _buildTarget(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final textTheme = Theme.of(context).textTheme;
    final videoIds = _word.videoIds;

    final word = Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Text(
          'Sign',
          textAlign: TextAlign.center,
          style: textTheme.titleMedium?.copyWith(
            color: colors.onSurfaceVariant,
          ),
        ),
        Text(
          _word.label,
          key: const ValueKey('word-practice-target'),
          textAlign: TextAlign.center,
          style: textTheme.displaySmall?.copyWith(
            color: colors.primary,
            fontWeight: FontWeight.bold,
          ),
        ),
        if (_word.hint != null)
          Text(
            _word.hint!,
            textAlign: TextAlign.center,
            style: textTheme.bodyMedium?.copyWith(
              color: colors.onSurfaceVariant,
            ),
          ),
      ],
    );
    if (videoIds.isEmpty) return word;

    // One player for the whole page: a new word swaps the video in place,
    // which is much faster than starting a new player.
    final video = SignVideoPanel(
      videoIds: videoIds,
      embedded: widget.embedVideo,
    );
    return LayoutBuilder(
      builder: (context, constraints) {
        if (constraints.maxWidth >= 640) {
          return Row(
            crossAxisAlignment: CrossAxisAlignment.center,
            children: [
              Expanded(child: word),
              const SizedBox(width: 16),
              // Large, so YouTube's overlay covers less of the sign.
              SizedBox(width: 460, child: video),
            ],
          );
        }
        return Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            word,
            const SizedBox(height: 8),
            Center(
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 400),
                child: video,
              ),
            ),
          ],
        );
      },
    );
  }

  Widget _buildStatus(BuildContext context) {
    final textTheme = Theme.of(context).textTheme;
    final colors = Theme.of(context).colorScheme;

    switch (_phase) {
      case _Phase.countdown:
        return const Text(
          'Get ready: frame your upper body and hands.',
          textAlign: TextAlign.center,
        );
      case _Phase.recording:
        return Column(
          children: [
            const Text('Recording… sign now!', textAlign: TextAlign.center),
            const SizedBox(height: 8),
            AnimatedBuilder(
              animation: _recordProgress,
              builder: (context, _) =>
                  LinearProgressIndicator(value: _recordProgress.value),
            ),
          ],
        );
      case _Phase.analyzing:
        return const Column(
          children: [
            Text('Checking your sign…', textAlign: TextAlign.center),
            SizedBox(height: 8),
            LinearProgressIndicator(),
          ],
        );
      case _Phase.result:
        return _ResultSummary(word: _word, prediction: _prediction!);
      case _Phase.idle:
        final error = _error;
        if (error != null) {
          return Text(
            error,
            textAlign: TextAlign.center,
            style: textTheme.bodyMedium?.copyWith(color: colors.error),
          );
        }
        return Text(
          'Press Record, then sign the word once during the '
          '${WordRecognizer.recordDuration.inSeconds} seconds of recording.',
          textAlign: TextAlign.center,
          style: textTheme.bodyMedium?.copyWith(color: colors.onSurfaceVariant),
        );
    }
  }

  Widget _buildActions(bool busy) {
    final correct =
        _phase == _Phase.result &&
        (_prediction?.personFound ?? false) &&
        _word.matches(_prediction?.gloss);
    final canRecord = !busy && _cameraReady;

    return Row(
      children: [
        Expanded(
          child: TextButton.icon(
            onPressed: withUiPop(busy ? null : () => _goTo(_index + 1)),
            icon: const Icon(Icons.skip_next_rounded),
            label: const Text('Skip'),
          ),
        ),
        const SizedBox(width: 12),
        Expanded(
          flex: 2,
          child: correct
              ? FilledButton.icon(
                  onPressed: withUiPop(() => _goTo(_index + 1)),
                  icon: const Icon(Icons.arrow_forward_rounded),
                  label: const Text('Next word'),
                )
              : FilledButton.icon(
                  onPressed: withUiPop(canRecord ? _startCountdown : null),
                  icon: const Icon(Icons.fiber_manual_record_rounded),
                  label: Text(_phase == _Phase.result ? 'Try again' : 'Record'),
                ),
        ),
      ],
    );
  }
}

class _ResultSummary extends StatelessWidget {
  const _ResultSummary({required this.word, required this.prediction});

  final SignWord word;
  final WordPrediction prediction;

  @override
  Widget build(BuildContext context) {
    final textTheme = Theme.of(context).textTheme;

    if (!prediction.personFound) {
      return Text(
        'Nobody was visible in most of the video. Step back so your upper '
        'body and hands are in frame.',
        textAlign: TextAlign.center,
        style: textTheme.bodyLarge?.copyWith(color: practiceIncorrectColor),
      );
    }

    final gloss = prediction.gloss;
    final correct = word.matches(gloss);
    final percent = (prediction.confidence * 100).round();
    // The other guesses help when the sign was close: is the target among
    // them? Variants of the same word are merged.
    final others = <String>{
      for (final (g, _) in prediction.top.skip(1)) labelForGloss(g),
    }..remove(gloss == null ? null : labelForGloss(gloss));

    return Column(
      children: [
        Row(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            Icon(
              correct ? Icons.check_circle_rounded : Icons.cancel_rounded,
              color: correct ? practiceCorrectColor : practiceIncorrectColor,
            ),
            const SizedBox(width: 8),
            Flexible(
              child: Text(
                correct
                    ? 'Correct! ($percent%)'
                    : 'Seen: ${gloss == null ? '—' : labelForGloss(gloss)} '
                          '($percent%)',
                style: textTheme.titleMedium?.copyWith(
                  color: correct
                      ? practiceCorrectColor
                      : practiceIncorrectColor,
                  fontWeight: FontWeight.bold,
                ),
              ),
            ),
          ],
        ),
        if (!correct && others.isNotEmpty)
          Text(
            'Other guesses: ${others.join(', ')}',
            textAlign: TextAlign.center,
            style: textTheme.bodySmall,
          ),
      ],
    );
  }
}
