import 'dart:async';

import 'package:camera/camera.dart';
import 'package:camera_macos/camera_macos.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

import '../services/audio_settings_service.dart';
import '../services/capture_cleanup.dart';
import '../services/letter_recognizer.dart';
import '../widgets/camera_preview_panel.dart';
import 'exercise.dart';

class SignRecognitionExercise extends Exercise {
  const SignRecognitionExercise({
    required this.targetLetter,
    required this.onResult,
    this.resetToken = 0,
    this.companion,
    this.onLetterSigned,
    super.key,
  });

  /// The letter to sign. Ignored when [onLetterSigned] is set.
  final String targetLetter;
  final ValueChanged<bool> onResult;
  final Object resetToken;

  /// Free signing: instead of checking [targetLetter], report every letter
  /// the learner signs clearly, and keep the camera running. A letter is
  /// reported once; the same letter again needs the hand to change first.
  final ValueChanged<String>? onLetterSigned;

  /// Shown beside the camera preview when there is room (e.g. Gragas).
  final Widget? companion;

  /// Below this width the companion is hidden so the camera keeps its room.
  static const companionMinWidth = 640.0;

  @override
  String get title => 'Sign Recognition';

  @override
  Widget build(BuildContext context) => _SignRecognitionCamera(
    targetLetter: targetLetter,
    onResult: onResult,
    resetToken: resetToken,
    companion: companion,
    onLetterSigned: onLetterSigned,
  );
}

class _SignRecognitionCamera extends StatefulWidget {
  const _SignRecognitionCamera({
    required this.targetLetter,
    required this.onResult,
    required this.resetToken,
    required this.companion,
    required this.onLetterSigned,
  });

  final String targetLetter;
  final ValueChanged<bool> onResult;
  final Object resetToken;
  final Widget? companion;
  final ValueChanged<String>? onLetterSigned;

  @override
  State<_SignRecognitionCamera> createState() => _SignRecognitionCameraState();
}

class _SignRecognitionCameraState extends State<_SignRecognitionCamera>
    with WidgetsBindingObserver {
  CameraController? _cameraController;
  CameraMacOSController? _macOSCameraController;
  final _letterRecognizer = LetterRecognizer();
  Timer? _recognitionTimer;
  bool _cameraEnabled = false;
  bool _cameraLoading = false;
  bool _recognizing = false;
  bool _resultSubmitted = false;
  int _matchStreak = 0;
  String? _cameraError;
  String? _recognitionStatus;
  String? _lastServerError;

  static const _framesToValidate = 3;

  /// Free signing: frames without the last reported letter before that
  /// letter can be reported again (so a held sign isn't typed twice, and a
  /// one-frame flicker doesn't count as letting go).
  static const _framesToRelease = 2;

  String? _candidate;
  String? _reported;
  int _releaseFrames = 0;
  static const _minConfidence = 0.8;
  static const _recognitionInterval = Duration(milliseconds: 400);

  String get _targetLetter => widget.targetLetter.trim().toUpperCase();

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) unawaited(_toggleCamera());
    });
  }

  @override
  void didUpdateWidget(covariant _SignRecognitionCamera oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.targetLetter != oldWidget.targetLetter ||
        widget.resetToken != oldWidget.resetToken) {
      _resultSubmitted = false;
      _matchStreak = 0;
      _candidate = null;
      _reported = null;
      _releaseFrames = 0;
      _recognitionStatus = null;
      if (_cameraEnabled) _startRecognition();
    }
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _recognitionTimer?.cancel();
    _letterRecognizer.close();
    _cameraController?.dispose();
    unawaited(_macOSCameraController?.destroy());
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.inactive ||
        state == AppLifecycleState.paused) {
      unawaited(_disableCamera());
    }
  }

  Future<void> _toggleCamera() async {
    if (_cameraLoading) return;
    if (_cameraEnabled) {
      await _disableCamera();
      return;
    }

    setState(() {
      _cameraLoading = true;
      _cameraError = null;
    });

    CameraController? controller;
    try {
      if (!kIsWeb && defaultTargetPlatform == TargetPlatform.macOS) {
        if (!mounted) return;
        setState(() {
          _cameraEnabled = true;
          _cameraLoading = false;
        });
        _startRecognition();
      } else if (!kIsWeb &&
          defaultTargetPlatform != TargetPlatform.android &&
          defaultTargetPlatform != TargetPlatform.iOS &&
          defaultTargetPlatform != TargetPlatform.windows) {
        setState(() {
          _cameraLoading = false;
          _cameraError = 'Camera preview is not supported on this platform.';
        });
      } else {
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
        _startRecognition();
      }
    } on CameraException catch (error) {
      await controller?.dispose();
      if (!mounted) return;
      setState(() {
        _cameraLoading = false;
        _cameraEnabled = false;
        _cameraController = null;
        _cameraError = _cameraErrorMessage(error);
      });
    } catch (error) {
      await controller?.dispose();
      if (!mounted) return;
      setState(() {
        _cameraLoading = false;
        _cameraEnabled = false;
        _cameraController = null;
        _cameraError = 'Could not open the camera: $error';
      });
    }
  }

  Future<void> _disableCamera() async {
    final cameraController = _cameraController;
    final macOSCameraController = _macOSCameraController;
    _recognitionTimer?.cancel();
    _recognitionTimer = null;
    if (mounted) {
      setState(() {
        _cameraEnabled = false;
        _cameraLoading = false;
        _cameraController = null;
        _macOSCameraController = null;
        _cameraError = null;
        _matchStreak = 0;
        _recognitionStatus = null;
        _lastServerError = null;
      });
    }
    await cameraController?.dispose();
    await macOSCameraController?.destroy();
  }

  void _startRecognition() {
    _recognitionTimer?.cancel();
    _recognitionTimer = Timer.periodic(
      _recognitionInterval,
      (_) => unawaited(_recognizeFrame()),
    );
  }

  Future<void> _recognizeFrame() async {
    if (_recognizing || !_cameraEnabled || _resultSubmitted) return;
    _recognizing = true;
    try {
      final image = await _captureFrame();
      if (image == null) return;
      final prediction = await _letterRecognizer.recognize(image);
      if (!mounted || !_cameraEnabled || _resultSubmitted) return;

      _lastServerError = null;
      final onLetterSigned = widget.onLetterSigned;
      if (onLetterSigned != null) {
        _onFreeSigning(prediction, onLetterSigned);
        return;
      }
      final matched =
          prediction.letter == _targetLetter &&
          prediction.confidence >= _minConfidence;
      setState(() {
        _recognitionStatus = prediction.describe();
        _matchStreak = matched ? _matchStreak + 1 : 0;
      });
      if (_matchStreak >= _framesToValidate) _submitResult(true);
    } on LetterServerException catch (error) {
      if (!mounted) return;
      setState(() => _recognitionStatus = null);
      if (_lastServerError != error.message) {
        _lastServerError = error.message;
        final colors = Theme.of(context).colorScheme;
        ScaffoldMessenger.of(context)
          ..hideCurrentSnackBar()
          ..showSnackBar(
            SnackBar(
              backgroundColor: colors.error,
              content: Text(
                error.message,
                style: TextStyle(color: colors.onError),
              ),
            ),
          );
      }
    } on Exception {
      // The camera was busy or closing; the next tick tries again.
    } finally {
      _recognizing = false;
    }
  }

  void _onFreeSigning(
    LetterPrediction prediction,
    ValueChanged<String> onLetterSigned,
  ) {
    final letter = prediction.letter?.trim().toUpperCase();
    final seen =
        prediction.handFound &&
            letter != null &&
            letter.isNotEmpty &&
            prediction.confidence >= _minConfidence
        ? letter
        : null;

    if (_reported != null) {
      _releaseFrames = seen == _reported ? 0 : _releaseFrames + 1;
      if (_releaseFrames >= _framesToRelease) _reported = null;
    }
    final streak = seen != null && seen == _candidate
        ? _matchStreak + 1
        : (seen == null ? 0 : 1);
    setState(() {
      _recognitionStatus = prediction.describe();
      _candidate = seen;
      _matchStreak = streak;
    });
    if (seen != null && seen != _reported && streak >= _framesToValidate) {
      _reported = seen;
      _releaseFrames = 0;
      _matchStreak = 0;
      onLetterSigned(seen);
    }
  }

  Future<Uint8List?> _captureFrame() async {
    final macOSCameraController = _macOSCameraController;
    if (macOSCameraController != null) {
      return (await macOSCameraController.takePicture())?.bytes;
    }

    final controller = _cameraController;
    if (controller == null ||
        !controller.value.isInitialized ||
        controller.value.isTakingPicture) {
      return null;
    }
    final picture = await controller.takePicture();
    try {
      return await picture.readAsBytes();
    } finally {
      unawaited(deleteCapture(picture.path));
    }
  }

  void _onMacOSCameraInitialized(CameraMacOSController controller) {
    if (!mounted || !_cameraEnabled) {
      unawaited(controller.destroy());
      return;
    }
    _macOSCameraController = controller;
  }

  String _cameraErrorMessage(CameraException error) {
    return switch (error.code) {
      'CameraAccessDenied' ||
      'CameraAccessDeniedWithoutPrompt' ||
      'CameraAccessRestricted' =>
        'Camera access is unavailable. Check your device permissions.',
      'NoCameraAvailable' => error.description ?? 'No camera was found.',
      _ => error.description ?? 'Could not open the camera (${error.code}).',
    };
  }

  void _submitResult(bool result) {
    if (_resultSubmitted) return;
    _resultSubmitted = true;
    _recognitionTimer?.cancel();
    _recognitionTimer = null;
    widget.onResult(result);
  }

  @override
  Widget build(BuildContext context) {
    final cameraTooltip = _cameraEnabled ? 'Close camera' : 'Open camera';
    final cameraToggle = Tooltip(
      message: cameraTooltip,
      child: IconButton.filledTonal(
        onPressed: withUiPop(
          _resultSubmitted || _cameraLoading ? null : _toggleCamera,
        ),
        icon: Icon(
          _cameraEnabled ? Icons.close_rounded : Icons.videocam_rounded,
        ),
      ),
    );

    final Widget cameraPanel =
        _cameraEnabled || _cameraLoading || _cameraError != null
        ? CameraPreviewPanel(
            isMacOS: !kIsWeb && defaultTargetPlatform == TargetPlatform.macOS,
            controller: _cameraController,
            isLoading: _cameraLoading,
            error: _cameraError,
            onMacOSCameraInitialized: _onMacOSCameraInitialized,
            topRightAction: cameraToggle,
          )
        : Center(
            child: CameraPreviewPanel(
              isMacOS: false,
              controller: null,
              isLoading: false,
              error: null,
              isBlank: true,
              onMacOSCameraInitialized: (_) {},
              topRightAction: cameraToggle,
            ),
          );

    return Column(
      children: [
        Expanded(
          child: LayoutBuilder(
            builder: (context, constraints) {
              final companion = widget.companion;
              if (companion == null ||
                  constraints.maxWidth <
                      SignRecognitionExercise.companionMinWidth) {
                return cameraPanel;
              }
              return Row(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Expanded(flex: 2, child: companion),
                  const SizedBox(width: 16),
                  Expanded(flex: 3, child: cameraPanel),
                ],
              );
            },
          ),
        ),
        if (_recognitionStatus != null && _cameraError == null)
          Padding(
            padding: const EdgeInsets.only(bottom: 8),
            child: Text(_recognitionStatus!, textAlign: TextAlign.center),
          ),
        Row(
          children: [
            Expanded(
              child: TextButton.icon(
                onPressed: withUiPop(
                  _resultSubmitted ? null : () => _submitResult(true),
                ),
                icon: const Icon(Icons.arrow_forward_rounded),
                label: const Text("Can't open camera right now."),
              ),
            ),
          ],
        ),
      ],
    );
  }
}
