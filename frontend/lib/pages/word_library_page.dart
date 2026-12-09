import 'package:flutter/material.dart';

import '../models/sign_words.dart';
import '../services/audio_settings_service.dart';
import 'word_practice_page.dart';

/// Every whole-word sign the word model knows, to pick one and practice it.
/// The Words tab of the cookbook (AlphabetLibraryPage).
class WordLibraryView extends StatefulWidget {
  const WordLibraryView({super.key});

  @override
  State<WordLibraryView> createState() => _WordLibraryViewState();
}

class _WordLibraryViewState extends State<WordLibraryView>
    with AutomaticKeepAliveClientMixin {
  String _query = '';

  // Keep the search when switching to the Letters tab and back.
  @override
  bool get wantKeepAlive => true;

  List<SignWord> get _visibleWords {
    final query = _query.trim().toLowerCase();
    if (query.isEmpty) return signWords;
    return signWords
        .where((word) => word.label.toLowerCase().contains(query))
        .toList();
  }

  void _practice(List<SignWord> words, int startIndex) {
    Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (_) => WordPracticePage(words: words, startIndex: startIndex),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    super.build(context);
    final colors = Theme.of(context).colorScheme;
    final textTheme = Theme.of(context).textTheme;
    final words = _visibleWords;

    return Center(
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 1000),
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Text(
                'Sign whole words',
                style: textTheme.headlineSmall?.copyWith(
                  fontWeight: FontWeight.bold,
                ),
              ),
              const SizedBox(height: 4),
              Text(
                'Choose a word, sign it in front of the camera, and the '
                'sign server tells you what it saw.',
                style: textTheme.bodyMedium?.copyWith(
                  color: colors.onSurfaceVariant,
                ),
              ),
              const SizedBox(height: 16),
              Row(
                children: [
                  Expanded(
                    child: TextField(
                      decoration: const InputDecoration(
                        prefixIcon: Icon(Icons.search_rounded),
                        hintText: 'Search a word',
                        border: OutlineInputBorder(),
                        isDense: true,
                      ),
                      onChanged: (value) => setState(() => _query = value),
                    ),
                  ),
                  const SizedBox(width: 12),
                  FilledButton.icon(
                    onPressed: withUiPop(
                      () => _practice(List.of(signWords)..shuffle(), 0),
                    ),
                    icon: const Icon(Icons.shuffle_rounded),
                    label: const Text('Random practice'),
                  ),
                ],
              ),
              const SizedBox(height: 16),
              Expanded(
                child: words.isEmpty
                    ? Center(
                        child: Text(
                          'No word matches "$_query".',
                          style: textTheme.bodyLarge,
                        ),
                      )
                    : LayoutBuilder(
                        builder: (context, constraints) {
                          final columns = (constraints.maxWidth / 180)
                              .floor()
                              .clamp(2, 6)
                              .toInt();
                          return GridView.builder(
                            padding: const EdgeInsets.only(bottom: 8),
                            gridDelegate:
                                SliverGridDelegateWithFixedCrossAxisCount(
                                  crossAxisCount: columns,
                                  crossAxisSpacing: 12,
                                  mainAxisSpacing: 12,
                                  childAspectRatio: 2,
                                ),
                            itemCount: words.length,
                            itemBuilder: (context, index) => _WordCard(
                              word: words[index],
                              onTap: () => _practice(words, index),
                            ),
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

class _WordCard extends StatelessWidget {
  const _WordCard({required this.word, required this.onTap});

  final SignWord word;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final textTheme = Theme.of(context).textTheme;
    final variants = word.glosses.length;
    final subtitle =
        word.hint ?? (variants > 1 ? '$variants ways to sign it' : null);

    return Card(
      key: ValueKey('word-${word.id}'),
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: withUiPop(onTap),
        child: Semantics(
          button: true,
          label: 'Practice the sign for ${word.label}',
          excludeSemantics: true,
          child: Padding(
            padding: const EdgeInsets.all(8),
            child: Column(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                Text(
                  word.label,
                  textAlign: TextAlign.center,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: textTheme.titleMedium?.copyWith(
                    color: colors.primary,
                    fontWeight: FontWeight.bold,
                  ),
                ),
                if (subtitle != null)
                  Text(
                    subtitle,
                    textAlign: TextAlign.center,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: textTheme.bodySmall?.copyWith(
                      color: colors.onSurfaceVariant,
                    ),
                  ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
