import 'package:flame/game.dart';
import 'package:firebase_core/firebase_core.dart';
import 'package:flutter/material.dart';
import 'package:frontend/game/menu_game.dart';
import 'package:frontend/pages/endless_practice_page.dart';
import 'package:frontend/pages/leaderboard_page.dart';
import 'package:frontend/pages/profile_page.dart';
import 'package:frontend/pages/quests_page.dart';
import 'package:frontend/pages/practice/focused_practice_loader_page.dart';
import 'package:frontend/services/auth_service.dart';
import 'package:frontend/services/user_profile_service.dart';
import 'package:frontend/theme/app_theme.dart';

import 'auth_gate.dart';
import 'firebase_options.dart';
import 'pages/home_page.dart';
import 'widgets/map_hud.dart';
import 'widgets/sound_settings_dialog.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await Firebase.initializeApp(options: DefaultFirebaseOptions.currentPlatform);
  final navigatorKey = GlobalKey<NavigatorState>();
  runApp(
    SignifyApp(
      navigatorKey: navigatorKey,
      game: MenuGame(
        onGarenPressed: () {
          navigatorKey.currentState?.push(
            MaterialPageRoute<void>(
              builder: (_) => const EndlessPracticePage(),
            ),
          );
        },
        onGragasPressed: () {
          navigatorKey.currentState?.push(
            MaterialPageRoute<void>(
              builder: (_) => const FocusedPracticeLoaderPage(),
            ),
          );
        },
        onQuestsPressed: () {
          navigatorKey.currentState?.push(
            MaterialPageRoute<void>(
              builder: (_) => const QuestsPage(),
            ),
          );
        },
        onLeaderboardPressed: () {
          navigatorKey.currentState?.push(
            MaterialPageRoute<void>(
              builder: (_) => const LeaderboardPage(),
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
              ),
            ),
          );
        },
      ),
    ),
  );
}

class SignifyApp extends StatefulWidget {
  const SignifyApp({
    super.key,
    this.game,
    this.navigatorKey,
    this.authStatus,
  });

  final MenuGame? game;
  final GlobalKey<NavigatorState>? navigatorKey;
  final Stream<bool>? authStatus;

  @override
  State<SignifyApp> createState() => _SignifyAppState();
}

class _SignifyAppState extends State<SignifyApp> {
  late final GlobalKey<NavigatorState> _navigatorKey =
      widget.navigatorKey ?? GlobalKey<NavigatorState>();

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
          ?child,
          GlobalSettingsButton(navigatorKey: _navigatorKey),
        ],
      ),
      home: AuthGate(
        menu: game == null
            ? const HomePage()
            : GameWidget<MenuGame>(
                game: game,
                overlayBuilderMap: {
                  'MapHud': (context, _) => const MapHud(),
                },
                initialActiveOverlays: const ['MapHud'],
              ),
        authStatus: authStatus,
      ),
    );
  }
}
