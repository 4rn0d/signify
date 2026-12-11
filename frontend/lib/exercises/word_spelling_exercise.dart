import 'package:flutter/material.dart';

import '../services/audio_settings_service.dart';
import 'exercise.dart';
import 'exercise_widgets.dart';
import 'sign_recognition_exercise.dart';

/// Spell a word letter by letter with the camera.
///
/// Nothing tells the learner which letter comes next: each letter they sign
/// fills the next blank, and the word is checked once every blank is filled.
/// "Delete" removes the last signed letter.
class WordSpellingExercise extends Exercise {
  const WordSpellingExercise({
    required this.word,
    required this.letters,
    required this.onResult,
    this.companion,
    super.key,
  });

  final String word;
  final List<String> letters;

  /// One entry per letter of the word: whether the learner signed it right.
  final ValueChanged<List<bool>> onResult;
  final Widget? companion;

  @override
  String get title => 'Spell a Word';

  @override
  Widget build(BuildContext context) => _WordSpellingSession(
    word: word,
    letters: letters,
    onResult: onResult,
    companion: companion,
  );
}

class _WordSpellingSession extends StatefulWidget {
  const _WordSpellingSession({
    required this.word,
    required this.letters,
    required this.onResult,
    required this.companion,
  });

  final String word;
  final List<String> letters;
  final ValueChanged<List<bool>> onResult;
  final Widget? companion;

  @override
  State<_WordSpellingSession> createState() => _WordSpellingSessionState();
}

class _WordSpellingSessionState extends State<_WordSpellingSession> {
  final List<String> _signed = [];
  bool _submitted = false;

  /// Bumped on "Delete" so the camera forgets the letter it last saw, and the
  /// same letter can be signed again right away.
  int _cameraSession = 0;

  List<String> get _expected => [
    for (final letter in widget.letters) letter.trim().toUpperCase(),
  ];

  @override
  void didUpdateWidget(covariant _WordSpellingSession oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.word != oldWidget.word) {
      _signed.clear();
      _submitted = false;
      _cameraSession++;
    }
  }

  void _onLetterSigned(String letter) {
    if (_submitted || _signed.length >= widget.letters.length) return;
    setState(() => _signed.add(letter));
    if (_signed.length == widget.letters.length) _submit();
  }

  void _submit() {
    if (_submitted) return;
    _submitted = true;
    final expected = _expected;
    widget.onResult(
      List.unmodifiable([
        for (var i = 0; i < expected.length; i++)
          i < _signed.length && _signed[i] == expected[i],
      ]),
    );
  }

  void _deleteLast() {
    setState(() {
      _signed.removeLast();
      _cameraSession++;
    });
  }

  @override
  Widget build(BuildContext context) {
    final textTheme = Theme.of(context).textTheme;
    return Column(
      children: [
        Text(
          'Spell this word using the camera.',
          style: textTheme.titleLarge,
          textAlign: TextAlign.center,
        ),
        const SizedBox(height: 8),
        Text(widget.word, style: textTheme.headlineMedium),
        const SizedBox(height: 12),
        _SpelledLetters(
          length: widget.letters.length,
          signed: _signed,
          expected: _submitted ? _expected : null,
        ),
        const SizedBox(height: 4),
        TextButton.icon(
          key: const ValueKey('delete-spelled-letter'),
          onPressed: withUiPop(
            _submitted || _signed.isEmpty ? null : _deleteLast,
          ),
          icon: const Icon(Icons.backspace_outlined),
          label: const Text('Delete'),
        ),
        const SizedBox(height: 4),
        Expanded(
          child: SignRecognitionExercise(
            // Unused in free signing; the blanks decide what is expected.
            targetLetter: '',
            resetToken: _cameraSession,
            onLetterSigned: _onLetterSigned,
            onResult: (_) {
              // "Can't open camera right now" skips the word as before.
              if (_submitted) return;
              _submitted = true;
              widget.onResult(
                List.unmodifiable(List.filled(widget.letters.length, true)),
              );
            },
            companion: widget.companion,
          ),
        ),
      ],
    );
  }
}

/// One underlined blank per letter; signed letters fill them from the left.
/// Once the word is checked ([expected] given), each letter turns green or
/// red.
class _SpelledLetters extends StatelessWidget {
  const _SpelledLetters({
    required this.length,
    required this.signed,
    required this.expected,
  });

  final int length;
  final List<String> signed;
  final List<String>? expected;

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final textTheme = Theme.of(context).textTheme;
    final expected = this.expected;

    return Semantics(
      label: 'Signed ${signed.length} of $length letters',
      child: Wrap(
        alignment: WrapAlignment.center,
        spacing: 10,
        runSpacing: 8,
        children: [
          for (var i = 0; i < length; i++)
            Builder(
              builder: (context) {
                final letter = i < signed.length ? signed[i] : null;
                final isNext = i == signed.length && expected == null;
                final Color color;
                if (expected == null || letter == null) {
                  color = colors.onSurface;
                } else {
                  color = letter == expected[i]
                      ? practiceCorrectColor
                      : practiceIncorrectColor;
                }
                return Container(
                  key: ValueKey('spelled-letter-$i'),
                  width: 40,
                  height: 52,
                  alignment: Alignment.bottomCenter,
                  decoration: BoxDecoration(
                    border: Border(
                      bottom: BorderSide(
                        width: isNext ? 3 : 2,
                        color: isNext ? colors.primary : colors.outline,
                      ),
                    ),
                  ),
                  child: Text(
                    letter ?? '',
                    style: textTheme.headlineMedium?.copyWith(
                      color: color,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                );
              },
            ),
        ],
      ),
    );
  }
}
