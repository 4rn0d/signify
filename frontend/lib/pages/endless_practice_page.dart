import 'dart:async';
import 'dart:math' as math;

import 'package:camera/camera.dart';
import 'package:camera_macos/camera_macos.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

import '../services/auth_service.dart';
import '../services/capture_cleanup.dart';
import '../services/learning_service.dart';
import '../services/letter_recognizer.dart';
import '../widgets/camera_preview_panel.dart';
import '../widgets/gragas_avatar.dart';
import '../widgets/liquid_progress_bar.dart';
import '../widgets/sign_prompt.dart';

class EndlessPracticePage extends StatefulWidget {
  const EndlessPracticePage({
    this.letters,
    this.practiceTitle = 'ENDLESS PRACTICE',
    this.walkthroughTargetKey,
    this.autoStartCamera = false,
    super.key,
  }) : assert(letters == null || letters.length > 0);

  final List<String>? letters;
  final String practiceTitle;
  final GlobalKey? walkthroughTargetKey;
  final bool autoStartCamera;

  @override
  State<EndlessPracticePage> createState() => _EndlessPracticePageState();
}

class _EndlessPracticePageState extends State<EndlessPracticePage>
    with WidgetsBindingObserver {
  final _gragasAvatarKey = GlobalKey();

  CameraController? _cameraController;
  CameraMacOSController? _macOSCameraController;
  bool _cameraEnabled = false;
  bool _cameraLoading = false;
  int _currentLetterIndex = 0;
  late List<String> _letters;

  /// The letter chosen in the A-Z grid. Null while the grid is showing
  /// (and always null when the page is given its own [letters] list).
  String? _pickedLetter;

  /// True after Done: Gragas celebrates and the prompt is replaced by the
  /// celebration card.
  bool _celebrating = false;

  /// Letters finished since this page opened (check mark in the grid).
  final Set<String> _practicedLetters = {};
  GragasAnimation _gragasAnimation = GragasAnimation.idle;
  int _gragasAnimationTrigger = 0;
  String? _cameraError;

  final _letterRecognizer = LetterRecognizer();
  Timer? _recognitionTimer;
  bool _recognizing = false;
  int _matchStreak = 0;
  String? _recognitionStatus;

  // A letter is validated once the model sees it in this many frames in a
  // row, at this confidence or more: a single frame would pass on a flicker.
  // 80% is the threshold of the Python letter demo.
  static const _framesToValidate = 3;
  static const _minConfidence = 0.8;
  static const _recognitionInterval = Duration(milliseconds: 400);

  static final List<String> _alphabet = List.unmodifiable(
    List.generate(26, (index) => String.fromCharCode(65 + index)),
  );

  String get _currentLetter => _letters[_currentLetterIndex];

  /// The A-Z grid is shown first, but only for the full alphabet: callers
  /// that pass their own [EndlessPracticePage.letters] go straight to practice.
  bool get _showingPicker => widget.letters == null && _pickedLetter == null;

  void _selectLetter(String letter) {
    setState(() {
      _pickedLetter = letter;
      _celebrating = false;
      _letters = List.unmodifiable([letter]);
      _currentLetterIndex = 0;
      _gragasAnimation = GragasAnimation.idle;
      _matchStreak = 0;
      _recognitionStatus = null;
    });
    // Open the camera right away so practice starts side by side.
    if (!_cameraEnabled && !_cameraLoading) unawaited(_toggleCamera());
  }

  String _nextLetter(String letter) =>
      String.fromCharCode((letter.codeUnitAt(0) - 65 + 1) % 26 + 65);

  void _practiceNextLetter() => _selectLetter(_nextLetter(_currentLetter));

  void _practiceAgain() => _selectLetter(_currentLetter);

  Future<void> _backToPicker() async {
    await _disableCamera();
    if (!mounted) return;
    setState(() {
      _pickedLetter = null;
      _celebrating = false;
      _letters = _alphabet;
      _currentLetterIndex = 0;
      _gragasAnimation = GragasAnimation.idle;
    });
  }

  void _onSignChecked(bool signCompleted) {
    if (_celebrating) return;
    unawaited(_recordLetterAttempt(signCompleted));
    if (!signCompleted) {
      setState(() {
        _matchStreak = 0;
        _recognitionStatus = 'Marked for more practice.';
      });
      return;
    }

    // One letter picked from the grid: celebrate instead of staying on it.
    final pickedLetter = _pickedLetter;
    if (pickedLetter != null) {
      _recognitionTimer?.cancel();
      _recognitionTimer = null;
      setState(() {
        _celebrating = true;
        _practicedLetters.add(pickedLetter);
        _matchStreak = 0;
        _gragasAnimation = GragasAnimation.drinkBarrel;
        _gragasAnimationTrigger++;
      });
      // Turning the camera off gives Gragas the whole stage.
      unawaited(_disableCamera());
      return;
    }

    setState(() {
      _matchStreak = 0;
      _gragasAnimation = GragasAnimation.drinkBarrel;
      _gragasAnimationTrigger++;
      _currentLetterIndex = (_currentLetterIndex + 1) % _letters.length;
    });
  }

  Future<void> _recordLetterAttempt(bool isCorrect) async {
    final uid = AuthService().currentUser?.uid;
    if (uid == null) return;
    try {
      await LearningService().recordLetterAttempt(
        uid: uid,
        exerciseType: 'recognition',
        letterId: _currentLetter,
        isCorrect: isCorrect,
      );
    } catch (error) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Could not save practice progress: $error')),
      );
    }
  }

  @override
  void initState() {
    super.initState();
    _letters = List.unmodifiable(
      widget.letters ??
          _alphabet,
    );
    WidgetsBinding.instance.addObserver(this);
    if (widget.autoStartCamera) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (mounted) unawaited(_toggleCamera());
      });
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
    if (_recognizing || !_cameraEnabled) return;
    _recognizing = true;
    try {
      final image = await _captureFrame();
      if (image == null) return;
      final prediction = await _letterRecognizer.recognize(image);
      if (!mounted || !_cameraEnabled) return;

      final matched =
          prediction.letter == _currentLetter &&
              prediction.confidence >= _minConfidence;
      setState(() {
        _recognitionStatus = prediction.describe();
        _matchStreak = matched ? _matchStreak + 1 : 0;
      });
      if (_matchStreak >= _framesToValidate) _onSignChecked(true);
    } on LetterServerException catch (error) {
      if (mounted) setState(() => _recognitionStatus = error.message);
    } on Exception {
      // The camera was busy or closing: the next tick tries again.
    } finally {
      _recognizing = false;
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

  @override
  Widget build(BuildContext context) {
    if (_showingPicker) {
      return _LetterPicker(
        letters: _alphabet,
        practiced: _practicedLetters,
        onSelect: _selectLetter,
        onBack: () => Navigator.of(context).pop(),
      );
    }

    // After picking a letter, back (button or system) returns to the grid.
    return PopScope(
      canPop: _pickedLetter == null,
      onPopInvokedWithResult: (didPop, result) {
        if (!didPop) unawaited(_backToPicker());
      },
      child: Stack(
        fit: StackFit.expand,
        children: [
          _buildPractice(context),
          if (_celebrating)
            const Positioned.fill(child: IgnorePointer(child: _ConfettiBurst())),
        ],
      ),
    );
  }

  Widget _buildPractice(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final cameraTooltip = _cameraEnabled ? 'Turn camera off' : 'Turn camera on';

    return Scaffold(
      body: SafeArea(
        child: LayoutBuilder(
          builder: (context, pageConstraints) {
            final compact = pageConstraints.maxHeight < 820;

            return Center(
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 1000),
                child: Padding(
                  padding: EdgeInsets.fromLTRB(
                    20,
                    compact ? 8 : 20,
                    20,
                    compact ? 12 : 24,
                  ),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      _TrainingHeader(
                        colors: colors,
                        completedLetters: _currentLetterIndex + 1,
                        totalLetters: _letters.length,
                        title: _pickedLetter == null
                            ? widget.practiceTitle
                            : 'PRACTICE · $_pickedLetter',
                        showProgress: _pickedLetter == null,
                        backTooltip: _pickedLetter == null
                            ? 'Back to menu'
                            : 'Back to letters',
                        onBack: _pickedLetter == null
                            ? () => Navigator.of(context).pop()
                            : () => unawaited(_backToPicker()),
                      ),
                      SizedBox(height: compact ? 8 : 20),
                      if (!compact) ...[
                        Text(
                          'Learn the alphabet',
                          textAlign: TextAlign.center,
                          style: Theme.of(context).textTheme.headlineSmall
                              ?.copyWith(fontWeight: FontWeight.bold),
                        ),
                        const SizedBox(height: 4),
                        Text(
                          'Watch Gragas, then try the sign yourself.',
                          textAlign: TextAlign.center,
                          style: Theme.of(context).textTheme.bodyMedium
                              ?.copyWith(color: colors.onSurfaceVariant),
                        ),
                        const SizedBox(height: 12),
                      ],
                      Expanded(
                        child: LayoutBuilder(
                          builder: (context, stageConstraints) {
                            final sideBySide = stageConstraints.maxWidth >= 720;
                            final characterPanel = _CharacterPanel(
                              letter: _currentLetter,
                              gragasAnimation: _gragasAnimation,
                              gragasAnimationTrigger: _gragasAnimationTrigger,
                              gragasAvatarKey: _gragasAvatarKey,
                              letterColor: colors.primary,
                              borderColor: colors.outlineVariant,
                            );
                            final cameraPanel = CameraPreviewPanel(
                              isMacOS:
                              !kIsWeb &&
                                  defaultTargetPlatform == TargetPlatform.macOS,
                              controller: _cameraController,
                              isLoading: _cameraLoading,
                              error: _cameraError,
                              onMacOSCameraInitialized:
                              _onMacOSCameraInitialized,
                            );

                            if (!(_cameraEnabled || _cameraLoading || _cameraError != null)) {
                              return characterPanel;
                            }

                            if (sideBySide) {
                              return Row(
                                children: [
                                  Expanded(flex: 1, child: characterPanel),
                                  const SizedBox(width: 16),
                                  Expanded(flex: 1, child: cameraPanel),
                                ],
                              );
                            }

                            return Column(
                              children: [
                                Expanded(flex: 1, child: characterPanel),
                                const SizedBox(height: 12),
                                Expanded(flex: 1, child: cameraPanel),
                              ],
                            );
                          },
                        ),
                      ),
                      SizedBox(height: compact ? 8 : 12),
                      _celebrating
                          ? _CelebrationCard(
                        letter: _currentLetter,
                        nextLetter: _nextLetter(_currentLetter),
                        onNext: _practiceNextLetter,
                        onAgain: _practiceAgain,
                        onBack: () => unawaited(_backToPicker()),
                      )
                          : _PracticePrompt(
                        key: widget.walkthroughTargetKey,
                        foregroundColor: colors.primary,
                        textColor: colors.onSurface,
                        secondaryTextColor: colors.onSurfaceVariant,
                        borderColor: colors.outlineVariant,
                        letter: _currentLetter,
                        cameraEnabled: _cameraEnabled,
                        cameraTooltip: cameraTooltip,
                        cameraError: _cameraError,
                        recognitionStatus: _cameraEnabled
                            ? _recognitionStatus
                            : null,
                        onCameraToggle: _toggleCamera,
                        onSignChecked: _onSignChecked,
                      ),
                    ],
                  ),
                ),
              ),
            );
          },
        ),
      ),
    );
  }
}

class _TrainingHeader extends StatelessWidget {
  const _TrainingHeader({
    required this.colors,
    required this.completedLetters,
    required this.totalLetters,
    required this.title,
    required this.onBack,
    this.showProgress = true,
    this.backTooltip = 'Back to menu',
  });

  final ColorScheme colors;
  final int completedLetters;
  final int totalLetters;
  final String title;
  final VoidCallback onBack;

  /// Hides the progress bar and the "x / y" counter (single-letter practice).
  final bool showProgress;
  final String backTooltip;

  @override
  Widget build(BuildContext context) {
    final progress = totalLetters == 0 ? 0.0 : completedLetters / totalLetters;

    return Row(
      children: [
        IconButton(
          tooltip: backTooltip,
          onPressed: onBack,
          icon: const Icon(Icons.arrow_back_rounded),
        ),
        const SizedBox(width: 4),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                title,
                style: Theme.of(context).textTheme.labelMedium?.copyWith(
                  color: colors.onSurfaceVariant,
                  fontWeight: FontWeight.bold,
                  letterSpacing: 1.2,
                ),
              ),
              if (showProgress) ...[
                const SizedBox(height: 8),
                LiquidProgressBar(value: progress, height: 10),
              ],
            ],
          ),
        ),
        if (showProgress) ...[
          const SizedBox(width: 12),
          Text(
            '$completedLetters / $totalLetters',
            style: Theme.of(
              context,
            ).textTheme.labelLarge?.copyWith(fontWeight: FontWeight.bold),
          ),
        ],
      ],
    );
  }
}

/// A-Z grid shown first: tap a letter to practice it.
class _LetterPicker extends StatelessWidget {
  const _LetterPicker({
    required this.letters,
    required this.practiced,
    required this.onSelect,
    required this.onBack,
  });

  final List<String> letters;
  final Set<String> practiced;
  final ValueChanged<String> onSelect;
  final VoidCallback onBack;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;

    return Scaffold(
      body: SafeArea(
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 1000),
            child: Padding(
              padding: const EdgeInsets.fromLTRB(20, 12, 20, 20),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Row(
                    children: [
                      IconButton(
                        tooltip: 'Back to menu',
                        onPressed: onBack,
                        icon: const Icon(Icons.arrow_back_rounded),
                      ),
                      const SizedBox(width: 4),
                      Text(
                        'ALPHABET',
                        style: theme.textTheme.labelMedium?.copyWith(
                          color: colors.onSurfaceVariant,
                          fontWeight: FontWeight.bold,
                          letterSpacing: 1.2,
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 12),
                  Text(
                    'Learn the alphabet',
                    textAlign: TextAlign.center,
                    style: theme.textTheme.headlineSmall?.copyWith(
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                  const SizedBox(height: 4),
                  Text(
                    'Pick a letter to practice its sign.',
                    textAlign: TextAlign.center,
                    style: theme.textTheme.bodyMedium?.copyWith(
                      color: colors.onSurfaceVariant,
                    ),
                  ),
                  const SizedBox(height: 20),
                  Expanded(
                    // Wrap (not GridView) so the last, shorter row is centered.
                    child: SingleChildScrollView(
                      child: Wrap(
                        alignment: WrapAlignment.center,
                        spacing: 12,
                        runSpacing: 12,
                        children: [
                          for (final letter in letters)
                            SizedBox(
                              width: 88,
                              height: 88,
                              child: _LetterTile(
                                letter: letter,
                                done: practiced.contains(letter),
                                onTap: () => onSelect(letter),
                              ),
                            ),
                        ],
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _LetterTile extends StatelessWidget {
  const _LetterTile({
    required this.letter,
    required this.onTap,
    this.done = false,
  });

  final String letter;
  final VoidCallback onTap;

  /// Practiced during this session: tinted tile with a check mark.
  final bool done;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;

    // Gold for practiced letters; the text shade adapts to light/dark theme.
    const gold = Color(0xFFFFC107);
    final goldText = theme.brightness == Brightness.dark
        ? const Color(0xFFFFD54F)
        : const Color(0xFF9A6B00);

    return Tooltip(
      message: done ? 'Practice $letter again' : 'Practice $letter',
      child: Material(
        color: done ? gold.withValues(alpha: 0.22) : colors.surface,
        clipBehavior: Clip.antiAlias,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(16),
          side: BorderSide(
            color: done ? gold : colors.outlineVariant,
            width: done ? 2 : 1,
          ),
        ),
        child: InkWell(
          onTap: onTap,
          child: Stack(
            children: [
              Center(
                child: Text(
                  letter,
                  style: theme.textTheme.headlineMedium?.copyWith(
                    color: done ? goldText : colors.primary,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ),
              if (done)
                Positioned(
                  top: 6,
                  right: 6,
                  child: Icon(
                    Icons.check_circle_rounded,
                    size: 18,
                    color: goldText,
                  ),
                ),
            ],
          ),
        ),
      ),
    );
  }
}

/// Replaces the practice prompt after Done.
class _CelebrationCard extends StatelessWidget {
  const _CelebrationCard({
    required this.letter,
    required this.nextLetter,
    required this.onNext,
    required this.onAgain,
    required this.onBack,
  });

  final String letter;
  final String nextLetter;
  final VoidCallback onNext;
  final VoidCallback onAgain;
  final VoidCallback onBack;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;

    return Container(
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        color: colors.surface,
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: colors.outlineVariant),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              Container(
                width: 48,
                height: 48,
                decoration: BoxDecoration(
                  color: colors.primary.withValues(alpha: 0.1),
                  borderRadius: BorderRadius.circular(14),
                ),
                child: Icon(Icons.celebration_rounded, color: colors.primary),
              ),
              const SizedBox(width: 14),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'Great job!',
                      style: theme.textTheme.titleMedium?.copyWith(
                        color: colors.onSurface,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                    const SizedBox(height: 3),
                    Text(
                      'You practiced the sign for $letter.',
                      style: theme.textTheme.bodyMedium?.copyWith(
                        color: colors.onSurfaceVariant,
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
          const SizedBox(height: 14),
          Row(
            children: [
              Expanded(
                child: FilledButton.tonalIcon(
                  onPressed: onAgain,
                  style: FilledButton.styleFrom(
                    minimumSize: const Size.fromHeight(58),
                  ),
                  icon: const Icon(Icons.replay_rounded, size: 24),
                  label: const Text('Practice again'),
                ),
              ),
              const SizedBox(width: 8),
              Expanded(
                child: FilledButton.icon(
                  onPressed: onNext,
                  style: FilledButton.styleFrom(
                    minimumSize: const Size.fromHeight(58),
                  ),
                  icon: const Icon(Icons.arrow_forward_rounded, size: 24),
                  label: Text('Next: $nextLetter'),
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Align(
            alignment: Alignment.centerRight,
            child: TextButton.icon(
              onPressed: onBack,
              icon: const Icon(Icons.grid_view_rounded, size: 18),
              label: const Text('Back to letters'),
            ),
          ),
        ],
      ),
    );
  }
}

/// One-shot confetti rain, drawn with a CustomPainter (no package needed).
class _ConfettiBurst extends StatefulWidget {
  const _ConfettiBurst();

  @override
  State<_ConfettiBurst> createState() => _ConfettiBurstState();
}

class _ConfettiBurstState extends State<_ConfettiBurst>
    with SingleTickerProviderStateMixin {
  late final AnimationController _controller = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 2600),
  )..forward();

  late final List<_ConfettiPiece> _pieces = _makePieces();

  static const _colors = [
    Colors.amber,
    Colors.pinkAccent,
    Colors.teal,
    Colors.lightBlue,
    Colors.orange,
    Colors.deepPurpleAccent,
    Colors.green,
  ];

  List<_ConfettiPiece> _makePieces() {
    final random = math.Random();
    return List.generate(
      80,
          (_) => _ConfettiPiece(
        x: random.nextDouble(),
        delay: random.nextDouble() * 0.45,
        sway: 10 + random.nextDouble() * 30,
        swayFrequency: 1 + random.nextDouble() * 2,
        phase: random.nextDouble() * 2 * math.pi,
        rotation: random.nextDouble() * 2 * math.pi,
        spin: (random.nextDouble() - 0.5) * 8 * math.pi,
        size: 8 + random.nextDouble() * 8,
        color: _colors[random.nextInt(_colors.length)],
      ),
    );
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: _controller,
      builder: (context, _) => CustomPaint(
        painter: _ConfettiPainter(_pieces, _controller.value),
        size: Size.infinite,
      ),
    );
  }
}

class _ConfettiPiece {
  const _ConfettiPiece({
    required this.x,
    required this.delay,
    required this.sway,
    required this.swayFrequency,
    required this.phase,
    required this.rotation,
    required this.spin,
    required this.size,
    required this.color,
  });

  final double x;
  final double delay;
  final double sway;
  final double swayFrequency;
  final double phase;
  final double rotation;
  final double spin;
  final double size;
  final Color color;
}

class _ConfettiPainter extends CustomPainter {
  _ConfettiPainter(this.pieces, this.t);

  final List<_ConfettiPiece> pieces;
  final double t;

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint();
    for (final piece in pieces) {
      final local = ((t - piece.delay) / (1 - piece.delay)).clamp(0.0, 1.0);
      if (local <= 0 || local >= 1) continue;

      final x = piece.x * size.width +
          math.sin(local * piece.swayFrequency * 2 * math.pi + piece.phase) *
              piece.sway;
      final y = -20 + local * (size.height + 40);
      final opacity = local > 0.8 ? (1 - local) / 0.2 : 1.0;

      paint.color = piece.color.withValues(alpha: opacity);
      canvas.save();
      canvas.translate(x, y);
      canvas.rotate(piece.rotation + local * piece.spin);
      canvas.drawRRect(
        RRect.fromRectAndRadius(
          Rect.fromCenter(
            center: Offset.zero,
            width: piece.size,
            height: piece.size * 0.5,
          ),
          const Radius.circular(2),
        ),
        paint,
      );
      canvas.restore();
    }
  }

  @override
  bool shouldRepaint(_ConfettiPainter oldDelegate) => oldDelegate.t != t;
}

class _CharacterPanel extends StatelessWidget {
  const _CharacterPanel({
    required this.letter,
    required this.gragasAnimation,
    required this.gragasAnimationTrigger,
    required this.gragasAvatarKey,
    required this.letterColor,
    required this.borderColor,
  });

  final String letter;
  final GragasAnimation gragasAnimation;
  final int gragasAnimationTrigger;
  final Key gragasAvatarKey;
  final Color letterColor;
  final Color borderColor;

  @override
  Widget build(BuildContext context) {
    return Column(
      children: [
        SignPrompt(
          letter: letter,
          letterColor: letterColor,
          borderColor: borderColor,
        ),
        const SizedBox(height: 4),
        Expanded(
          child: GragasAvatar(
            key: gragasAvatarKey,
            animation: gragasAnimation,
            animationTrigger: gragasAnimationTrigger,
          ),
        ),
      ],
    );
  }
}

class _PracticePrompt extends StatelessWidget {
  const _PracticePrompt({
    super.key,
    required this.foregroundColor,
    required this.textColor,
    required this.secondaryTextColor,
    required this.borderColor,
    required this.letter,
    required this.cameraEnabled,
    required this.cameraTooltip,
    required this.cameraError,
    required this.recognitionStatus,
    required this.onCameraToggle,
    required this.onSignChecked,
  });

  final Color foregroundColor;
  final Color textColor;
  final Color secondaryTextColor;
  final Color borderColor;
  final String letter;
  final bool cameraEnabled;
  final String cameraTooltip;
  final String? cameraError;
  final String? recognitionStatus;
  final VoidCallback onCameraToggle;
  final ValueChanged<bool> onSignChecked;

  @override
  Widget build(BuildContext context) {
    final surfaceColor = Theme.of(context).colorScheme.surface;
    return Container(
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        color: surfaceColor,
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: borderColor),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              Container(
                width: 48,
                height: 48,
                decoration: BoxDecoration(
                  color: foregroundColor.withValues(alpha: 0.1),
                  borderRadius: BorderRadius.circular(14),
                ),
                child: Icon(Icons.front_hand_rounded, color: foregroundColor),
              ),
              const SizedBox(width: 14),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'Your turn',
                      style: Theme.of(context).textTheme.titleMedium?.copyWith(
                        color: textColor,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                    const SizedBox(height: 3),
                    Text(
                      'Practice the ASL sign for $letter.',
                      style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                        color: secondaryTextColor,
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
          const SizedBox(height: 14),
          Row(
            children: [
              Expanded(
                child: Tooltip(
                  message: cameraTooltip,
                  child: FilledButton.tonalIcon(
                    onPressed: onCameraToggle,
                    style: FilledButton.styleFrom(
                      minimumSize: const Size.fromHeight(58),
                    ),
                    icon: Icon(
                      cameraEnabled
                          ? Icons.videocam_rounded
                          : Icons.videocam_outlined,
                      size: 24,
                    ),
                    label: Text(
                      cameraEnabled
                          ? 'Turn camera off'
                          : 'Practice with camera (optional)',
                      textAlign: TextAlign.center,
                    ),
                  ),
                ),
              ),
              const SizedBox(width: 8),
              Expanded(
                child: FilledButton.icon(
                  onPressed: () => onSignChecked(true),
                  style: FilledButton.styleFrom(
                    minimumSize: const Size.fromHeight(58),
                  ),
                  icon: Icon(Icons.arrow_forward_rounded, size: 24),
                  label: const Text('Done'),
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Align(
            alignment: Alignment.centerRight,
            child: TextButton(
              onPressed: () => onSignChecked(false),
              style: TextButton.styleFrom(
                minimumSize: const Size(0, 30),
                padding: EdgeInsets.zero,
                tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                visualDensity: VisualDensity.compact,
              ),
              child: const Text('I need more practice'),
            ),
          ),
          if (recognitionStatus != null && cameraError == null) ...[
            const SizedBox(height: 8),
            Text(
              recognitionStatus!,
              textAlign: TextAlign.center,
              style: Theme.of(
                context,
              ).textTheme.bodySmall?.copyWith(color: secondaryTextColor),
            ),
          ],
          if (cameraError != null) ...[
            const SizedBox(height: 8),
            Text(
              cameraError!,
              textAlign: TextAlign.center,
              style: Theme.of(context).textTheme.bodySmall?.copyWith(
                color: Theme.of(context).colorScheme.error,
              ),
            ),
          ],
        ],
      ),
    );
  }
}