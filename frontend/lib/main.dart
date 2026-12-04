import 'dart:async';

import 'package:flame/game.dart';
import 'package:firebase_core/firebase_core.dart';
import 'package:flutter/material.dart';
import 'package:frontend/game/menu_game.dart';
import 'package:frontend/pages/alphabet_library_page.dart';
import 'package:frontend/pages/endless_practice_page.dart';
import 'package:frontend/pages/leaderboard_page.dart';
import 'package:frontend/pages/profile_page.dart';
import 'package:frontend/pages/quests_page.dart';
import 'package:frontend/pages/practice/focused_practice_loader_page.dart';
import 'package:frontend/services/auth_service.dart';
import 'package:frontend/services/user_profile_service.dart';
import 'package:frontend/theme/app_theme.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'auth_gate.dart';
import 'firebase_options.dart';
import 'pages/home_page.dart';
import 'widgets/map_hud.dart';
import 'widgets/sound_settings_dialog.dart';
import 'widgets/walkthrough_overlay.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await Firebase.initializeApp(options: DefaultFirebaseOptions.currentPlatform);
  final navigatorKey = GlobalKey<NavigatorState>();
  final profileWalkthroughKey = GlobalKey();
  final questsWalkthroughKey = GlobalKey();
  final leaderboardWalkthroughKey = GlobalKey();
  final practiceWalkthroughKey = GlobalKey();
  final endlessPracticeWalkthroughKey = GlobalKey();
  final alphabetWalkthroughKey = GlobalKey();
  runApp(
    SignifyApp(
      navigatorKey: navigatorKey,
      game: MenuGame(
        onGarenPressed: () {
          navigatorKey.currentState?.push(
            MaterialPageRoute<void>(
              builder: (_) => EndlessPracticePage(
                walkthroughTargetKey: endlessPracticeWalkthroughKey,
              ),
            ),
          );
        },
        onCookbookPressed: () {
          navigatorKey.currentState?.push(
            MaterialPageRoute<void>(
              builder: (_) => AlphabetLibraryPage(
                walkthroughTargetKey: alphabetWalkthroughKey,
              ),
            ),
          );
        },
        onGragasPressed: () {
          navigatorKey.currentState?.push(
            MaterialPageRoute<void>(
              builder: (_) => FocusedPracticeLoaderPage(
                walkthroughTargetKey: practiceWalkthroughKey,
              ),
            ),
          );
        },
        onQuestsPressed: () {
          navigatorKey.currentState?.push(
            MaterialPageRoute<void>(
              builder: (_) =>
                  QuestsPage(walkthroughTargetKey: questsWalkthroughKey),
            ),
          );
        },
        onLeaderboardPressed: () {
          navigatorKey.currentState?.push(
            MaterialPageRoute<void>(
              builder: (_) => LeaderboardPage(
                walkthroughTargetKey: leaderboardWalkthroughKey,
              ),
            ),
          );
        },
        onProfilePressed: () {
          final user = AuthService().currentUser;
          if (user == null) {
            final context = navigatorKey.currentContext;
            if (context != null) {
              ScaffoldMessenger.of(context).showSnackBar(
                const SnackBar(
                  content: Text('No signed-in user was found.'),
                ),
              );
            }
            return;
          }

          final profile = UserProfileService().loadOrCreateProfile(user);
          navigatorKey.currentState?.push(
            MaterialPageRoute<void>(
              builder: (_) => ProfilePage(
                email: user.email,
                profile: profile,
                walkthroughTargetKey: profileWalkthroughKey,
              ),
            ),
          );
        },
      ),
      endlessPracticeWalkthroughKey: endlessPracticeWalkthroughKey,
      alphabetWalkthroughKey: alphabetWalkthroughKey,
      profileWalkthroughKey: profileWalkthroughKey,
      questsWalkthroughKey: questsWalkthroughKey,
      leaderboardWalkthroughKey: leaderboardWalkthroughKey,
      practiceWalkthroughKey: practiceWalkthroughKey,
    ),
  );
}

class SignifyApp extends StatefulWidget {
  const SignifyApp({
    super.key,
    this.game,
    this.navigatorKey,
    this.authStatus,
    this.profileWalkthroughKey,
    this.questsWalkthroughKey,
    this.leaderboardWalkthroughKey,
    this.practiceWalkthroughKey,
    this.endlessPracticeWalkthroughKey,
    this.alphabetWalkthroughKey,
  });

  final MenuGame? game;
  final GlobalKey<NavigatorState>? navigatorKey;
  final Stream<bool>? authStatus;
  final GlobalKey? profileWalkthroughKey;
  final GlobalKey? questsWalkthroughKey;
  final GlobalKey? leaderboardWalkthroughKey;
  final GlobalKey? practiceWalkthroughKey;
  final GlobalKey? endlessPracticeWalkthroughKey;
  final GlobalKey? alphabetWalkthroughKey;

  @override
  State<SignifyApp> createState() => _SignifyAppState();
}

class _SignifyAppState extends State<SignifyApp> {
  late final GlobalKey<NavigatorState> _navigatorKey =
      widget.navigatorKey ?? GlobalKey<NavigatorState>();
  late final _profileWalkthroughKey =
      widget.profileWalkthroughKey ?? GlobalKey();
  late final _questsWalkthroughKey = widget.questsWalkthroughKey ?? GlobalKey();
  late final _leaderboardWalkthroughKey =
      widget.leaderboardWalkthroughKey ?? GlobalKey();
  late final _practiceWalkthroughKey =
      widget.practiceWalkthroughKey ?? GlobalKey();
  late final _endlessPracticeWalkthroughKey =
      widget.endlessPracticeWalkthroughKey ?? GlobalKey();
  late final _alphabetWalkthroughKey =
      widget.alphabetWalkthroughKey ?? GlobalKey();
  final _walkthroughActive = ValueNotifier(false);
  int? _walkthroughStep;
  String? _walkthroughUid;
  bool _checkingWalkthrough = false;

  @override
  void initState() {
    super.initState();
    widget.game?.onWalkthroughDestinationSelected =
        _onWalkthroughDestinationSelected;
  }

  @override
  void didUpdateWidget(covariant SignifyApp oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.game != widget.game) {
      oldWidget.game?.onWalkthroughDestinationSelected = null;
      widget.game?.onWalkthroughDestinationSelected =
          _onWalkthroughDestinationSelected;
    }
  }

  @override
  void dispose() {
    widget.game?.onWalkthroughDestinationSelected = null;
    _walkthroughActive.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final game = widget.game;
    final authStatus = widget.authStatus;
    final theme = AppTheme.light;

    return MaterialApp(
      navigatorKey: _navigatorKey,
      title: 'Signify',
      theme: theme.copyWith(
        appBarTheme: theme.appBarTheme.copyWith(
          actionsPadding: const EdgeInsets.only(
            right: globalSettingsButtonReservedWidth,
          ),
        ),
      ),
      builder: (context, child) => Stack(
        children: [
          if (child != null)
            AbsorbPointer(
              absorbing:
                  _checkingWalkthrough || _isWalkthroughPage(_walkthroughStep),
              child: child,
            ),
          AbsorbPointer(
            absorbing: _isWalkthroughPage(_walkthroughStep),
            child: GlobalSettingsButton(navigatorKey: _navigatorKey),
          ),
          if (_walkthroughStep case final step?)
            WalkthroughOverlay(
              step: step,
              targetKey: _walkthroughTargetKey(step),
              onNext: _advanceWalkthrough,
              onSkip: () => unawaited(_finishWalkthrough()),
            ),
        ],
      ),
      home: AuthGate(
        menu: game == null
            ? const HomePage()
            : GameWidget<MenuGame>(
                game: game,
                overlayBuilderMap: {
                  'MapHud': (context, _) => MapHud(
                    walkthroughActive: _walkthroughActive,
                    onReplayWalkthrough: _replayWalkthrough,
                  ),
                },
                initialActiveOverlays: const ['MapHud'],
              ),
        authStatus: authStatus,
        onAuthenticated: _startWalkthrough,
        onUnauthenticated: _stopWalkthrough,
      ),
    );
  }

  GlobalKey? _walkthroughTargetKey(int step) => switch (step) {
    1 => _profileWalkthroughKey,
    3 => _questsWalkthroughKey,
    5 => _leaderboardWalkthroughKey,
    7 => _practiceWalkthroughKey,
    10 => _alphabetWalkthroughKey,
    12 => _endlessPracticeWalkthroughKey,
    _ => null,
  };

  bool _isWalkthroughPage(int? step) =>
      step == 1 ||
      step == 3 ||
      step == 5 ||
      step == 7 ||
      step == 10 ||
      step == 12;

  String? _walkthroughMapTarget(int step) => switch (step) {
    0 || 1 => 'profile',
    2 || 3 => 'quests',
    4 || 5 => 'leaderboard',
    6 || 7 => 'gragas',
    8 => 'kitchen',
    9 => 'cookbook',
    11 => 'garen',
    _ => null,
  };

  Future<void> _startWalkthrough() async {
    if (_checkingWalkthrough ||
        _walkthroughStep != null ||
        widget.game == null) {
      return;
    }
    final user = AuthService().currentUser;
    if (user == null) return;

    setState(() => _checkingWalkthrough = true);
    _walkthroughActive.value = true;
    _walkthroughUid = user.uid;
    try {
      final preferences = await SharedPreferences.getInstance();
      if (preferences.getBool(_walkthroughPreferenceKey(user.uid)) == true) {
        _walkthroughUid = null;
        _walkthroughActive.value = false;
        return;
      }
    } catch (error) {
      _showWalkthroughStorageError(error);
    } finally {
      if (mounted) setState(() => _checkingWalkthrough = false);
    }

    if (!mounted || AuthService().currentUser?.uid != user.uid) {
      _walkthroughUid = null;
      _walkthroughActive.value = false;
      return;
    }
    _beginWalkthrough(user.uid);
  }

  void _beginWalkthrough(String uid) {
    _walkthroughUid = uid;
    _walkthroughActive.value = true;
    setState(() => _walkthroughStep = 0);
    _showWalkthroughStep(0);
  }

  void _replayWalkthrough() {
    if (_walkthroughStep != null || _checkingWalkthrough) return;
    final user = AuthService().currentUser;
    if (user != null) _beginWalkthrough(user.uid);
  }

  String _walkthroughPreferenceKey(String uid) => 'walkthrough_completed_$uid';

  void _advanceWalkthrough() {
    final step = _walkthroughStep;
    if (step == null) return;
    if (step == 12) {
      unawaited(_finishWalkthrough());
      return;
    }
    if (step == 10) {
      _returnToTavern(11);
      return;
    }
    if (step.isOdd && step < 8) _returnToTavern(step + 1);
  }

  void _returnToTavern(int nextStep) {
    _navigatorKey.currentState?.popUntil((route) => route.isFirst);
    setState(() => _walkthroughStep = nextStep);
    _showWalkthroughStep(nextStep);
  }

  void _showWalkthroughStep(int step) {
    final game = widget.game;
    if (game == null) return;
    if (step == 0 || step == 8) game.showWalkthroughRoom(kitchen: false);
    if (step == 11) game.showWalkthroughRoom(kitchen: true);
    game.setWalkthroughTarget(_walkthroughMapTarget(step));
  }

  bool _onWalkthroughDestinationSelected(String destination) {
    final step = _walkthroughStep;
    if (step == null) return true;
    final nextStep = switch ((step, destination)) {
      (0, 'profile') => 1,
      (2, 'quests') => 3,
      (4, 'leaderboard') => 5,
      (6, 'gragas') => 7,
      (8, 'kitchen') => 9,
      (9, 'cookbook') => 10,
      (11, 'garen') => 12,
      _ => null,
    };
    if (nextStep == null) return false;
    setState(() => _walkthroughStep = nextStep);
    widget.game?.setWalkthroughTarget(_walkthroughMapTarget(nextStep));
    return true;
  }

  Future<void> _finishWalkthrough() async {
    final uid = _walkthroughUid;
    setState(() => _walkthroughStep = null);
    _walkthroughActive.value = false;
    widget.game?.setWalkthroughTarget(null);

    if (uid != null) {
      try {
        final preferences = await SharedPreferences.getInstance();
        final saved = await preferences.setBool(
          _walkthroughPreferenceKey(uid),
          true,
        );
        if (!saved) _showWalkthroughStorageError('Could not save completion.');
      } catch (error) {
        _showWalkthroughStorageError(error);
      }
    }

    _walkthroughUid = null;
  }

  void _stopWalkthrough() {
    if (_walkthroughStep != null) {
      setState(() => _walkthroughStep = null);
    }
    _walkthroughActive.value = false;
    widget.game?.setWalkthroughTarget(null);
    _walkthroughUid = null;
  }

  void _showWalkthroughStorageError(Object error) {
    final context = _navigatorKey.currentContext;
    if (context == null) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(content: Text('Could not save walkthrough progress: $error')),
    );
  }
}
