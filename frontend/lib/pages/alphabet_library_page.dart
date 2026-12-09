import 'package:flutter/material.dart';

import 'endless_practice_page.dart';
import 'word_library_page.dart';

/// The cookbook: every sign the app teaches, letters in one tab and whole
/// words in the other.
class AlphabetLibraryPage extends StatelessWidget {
  const AlphabetLibraryPage({this.walkthroughTargetKey, super.key});

  static const alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ';

  /// The letter A card, highlighted by the onboarding walkthrough.
  final GlobalKey? walkthroughTargetKey;

  @override
  Widget build(BuildContext context) {
    return DefaultTabController(
      length: 2,
      child: Scaffold(
        appBar: AppBar(
          title: const Text('Cookbook'),
          bottom: const TabBar(
            tabs: [
              Tab(
                key: ValueKey('cookbook-tab-letters'),
                icon: Icon(Icons.abc_rounded),
                text: 'Letters',
              ),
              Tab(
                key: ValueKey('cookbook-tab-words'),
                icon: Icon(Icons.sign_language_rounded),
                text: 'Words',
              ),
            ],
          ),
        ),
        body: SafeArea(
          child: TabBarView(
            children: [
              _LetterLibrary(walkthroughTargetKey: walkthroughTargetKey),
              const WordLibraryView(),
            ],
          ),
        ),
      ),
    );
  }
}

class _LetterLibrary extends StatelessWidget {
  const _LetterLibrary({required this.walkthroughTargetKey});

  final GlobalKey? walkthroughTargetKey;

  static const alphabet = AlphabetLibraryPage.alphabet;

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    return Center(
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 1000),
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Text(
                'Explore the alphabet',
                style: Theme.of(context).textTheme.headlineSmall?.copyWith(
                  fontWeight: FontWeight.bold,
                ),
              ),
              const SizedBox(height: 4),
              Text(
                'Choose a letter to see its ASL sign and practice it.',
                style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                  color: colors.onSurfaceVariant,
                ),
              ),
              const SizedBox(height: 16),
              Expanded(
                child: LayoutBuilder(
                  builder: (context, constraints) {
                    final columns = (constraints.maxWidth / 120)
                        .floor()
                        .clamp(2, 8)
                        .toInt();
                    return GridView.builder(
                      padding: const EdgeInsets.only(bottom: 8),
                      gridDelegate: SliverGridDelegateWithFixedCrossAxisCount(
                        crossAxisCount: columns,
                        crossAxisSpacing: 12,
                        mainAxisSpacing: 12,
                        childAspectRatio: 0.82,
                      ),
                      itemCount: alphabet.length,
                      itemBuilder: (context, index) {
                        final letter = alphabet[index];
                        return Card(
                          key: letter == 'A'
                              ? walkthroughTargetKey
                              : ValueKey('alphabet-letter-$letter'),
                          clipBehavior: Clip.antiAlias,
                          child: InkWell(
                            onTap: () {
                              Navigator.of(context).push(
                                MaterialPageRoute<void>(
                                  builder: (_) => EndlessPracticePage(
                                    letters: [letter],
                                    practiceTitle: 'LETTER PRACTICE',
                                    autoStartCamera: true,
                                  ),
                                ),
                              );
                            },
                            child: Semantics(
                              button: true,
                              label: 'Practice letter $letter',
                              child: Padding(
                                padding: const EdgeInsets.all(8),
                                child: Column(
                                  children: [
                                    Expanded(
                                      child: Image.asset(
                                        'assets/asl-signs/$letter.png',
                                        fit: BoxFit.contain,
                                        // Pixel art: no smoothing, as in
                                        // ExerciseSignImage.
                                        filterQuality: FilterQuality.none,
                                        semanticLabel: 'ASL sign for $letter',
                                      ),
                                    ),
                                    const SizedBox(height: 4),
                                    Text(
                                      letter,
                                      style: Theme.of(context)
                                          .textTheme
                                          .titleLarge
                                          ?.copyWith(
                                            color: colors.primary,
                                            fontWeight: FontWeight.bold,
                                          ),
                                    ),
                                  ],
                                ),
                              ),
                            ),
                          ),
                        );
                      },
                    );
                  },
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
