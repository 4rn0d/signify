import 'package:flutter/material.dart';

import '../services/audio_settings_service.dart';
import 'profile_page.dart';
import '../services/auth_service.dart';
import '../services/user_profile_service.dart';
import 'practice/focused_practice_loader_page.dart';

class HomePage extends StatelessWidget {
  const HomePage({super.key});

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    return Scaffold(
      body: SafeArea(
        child: Center(
          child: Padding(
            padding: const EdgeInsets.all(24),
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 420),
              child: Column(
                mainAxisAlignment: MainAxisAlignment.center,
                mainAxisSize: MainAxisSize.min,
                children: [
                  Icon(
                    Icons.waving_hand_rounded,
                    size: 56,
                    color: colors.primary,
                  ),
                  const SizedBox(height: 16),
                  Text(
                    'Signify',
                    textAlign: TextAlign.center,
                    style: Theme.of(context).textTheme.displaySmall?.copyWith(
                          color: colors.primary,
                          fontWeight: FontWeight.bold,
                        ),
                  ),
                  const SizedBox(height: 12),
                  Text(
                    'Learn sign language, one sign at a time.',
                    textAlign: TextAlign.center,
                    style: Theme.of(context)
                        .textTheme
                        .bodyLarge
                        ?.copyWith(color: colors.onSurfaceVariant),
                  ),
                  const SizedBox(height: 32),
                  SizedBox(
                    width: double.infinity,
                    child: FilledButton.icon(
                      onPressed: withUiPop(() {
                        Navigator.of(context).push(
                          MaterialPageRoute<void>(
                            builder: (_) => const FocusedPracticeLoaderPage(),
                          ),
                        );
                      }),
                      icon: const Icon(Icons.play_arrow_rounded),
                      label: const Text('Start practicing'),
                    ),
                  ),
                  TextButton.icon(
                    onPressed: withUiPop(() {
                      final user = AuthService().currentUser;
                      if (user == null) {
                        ScaffoldMessenger.of(context).showSnackBar(
                          const SnackBar(
                            content: Text('No signed-in user was found.'),
                          ),
                        );
                        return;
                      }

                      final profile = UserProfileService().loadOrCreateProfile(
                        user,
                      );
                      Navigator.of(context).push(
                        MaterialPageRoute<void>(
                          builder: (context) =>
                              ProfilePage(email: user.email, profile: profile),
                        ),
                      );
                    }),
                    icon: const Icon(Icons.person_outline),
                    label: const Text('Profile'),
                  ),
                  TextButton.icon(
                    onPressed: withUiPop(() async {
                      try {
                        await AuthService().signOut();
                      } catch (error) {
                        if (!context.mounted) return;
                        ScaffoldMessenger.of(context).showSnackBar(
                          SnackBar(
                            content: Text('Could not sign out: $error'),
                          ),
                        );
                      }
                    }),
                    icon: const Icon(Icons.logout),
                    label: const Text('Log out'),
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
