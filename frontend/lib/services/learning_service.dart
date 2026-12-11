import 'package:flutter/foundation.dart';
import 'package:cloud_firestore/cloud_firestore.dart';
import 'package:frontend/models/learning_models.dart';
import 'package:frontend/models/sign_words.dart';

class LearningService {
  static const xpPerCorrectExercise = 10;

  LearningService({FirebaseFirestore? firestore})
    : _firestore = firestore ?? FirebaseFirestore.instance;

  final FirebaseFirestore _firestore;

  DocumentReference<Map<String, dynamic>> get _configDocument =>
      _firestore.collection('learningConfig').doc('default');

  CollectionReference<Map<String, dynamic>> get _letters =>
      _firestore.collection('letters');

  CollectionReference<Map<String, dynamic>> get _words =>
      _firestore.collection('words');

  CollectionReference<Map<String, dynamic>> _userCollection(String uid) {
    if (uid.trim().isEmpty) {
      throw ArgumentError.value(uid, 'uid', 'A signed-in user is required.');
    }
    return _firestore.collection('users').doc(uid).collection('letterProgress');
  }

  Future<LearningConfig> loadConfig() async {
    final snapshot = await _configDocument.get();
    final data = snapshot.data();
    if (data == null) {
      throw StateError('Firestore document learningConfig/default is missing.');
    }
    return LearningConfig.fromMap(data);
  }

  Future<LearningBlock> generateLearningBlock(
    String uid, {
    String? language,
  }) async {
    final configFuture = loadConfig();
    final lettersFuture = _letters.where('isActive', isEqualTo: true).get();
    final wordsFuture = _words.where('isActive', isEqualTo: true).get();
    final progressFuture = _loadProgress(uid);
    final config = await configFuture;
    final progress = await progressFuture;
    final activeLetters = (await lettersFuture).docs
        .map((doc) => LearningLetter.fromMap(doc.id, doc.data()))
        .where((letter) => language == null || letter.matchesLanguage(language))
        .toList(growable: false);

    final firestoreWords = _eligible(
      await wordsFuture,
      progress,
      config,
      language,
    );
    final known = {for (final word in firestoreWords) word.normalizedText};
    final builtInWords = builtInSpellingWords(activeLetters)
        .where((word) => !known.contains(word.normalizedText))
        .where(
          (word) => word.isEligible(
            progressByLetterId: progress,
            spellingEligibilityThreshold: config.spellingEligibilityThreshold,
          ),
        );
    if (kDebugMode) {
      debugPrint(
        '[spelling] ${firestoreWords.length} eligible Firestore words + '
        '${builtInWords.length} eligible built-in words',
      );
    }

    return LearningBlock.generate(
      activeLetters: activeLetters,
      progressByLetterId: progress,
      config: config,
      spellingWords: [...firestoreWords, ...builtInWords],
    );
  }

  /// Longest built-in word offered for spelling.
  static const maxBuiltInSpellingLength = 8;

  /// Spelling words made from the app's whole-word sign list ([signWords]),
  /// so spelling works without a Firestore `words` collection. Only single
  /// words of plain letters, short enough to spell, whose every letter is
  /// one of [letters].
  static List<LearningWord> builtInSpellingWords(
    Iterable<LearningLetter> letters,
  ) {
    final letterIdByCharacter = {
      for (final letter in letters)
        if (letter.isActive) letter.character.trim().toUpperCase(): letter.id,
    };
    final plain = RegExp(r'^[A-Za-z]+$');
    final words = <LearningWord>[];
    final seen = <String>{};
    for (final sign in signWords) {
      final label = sign.label.trim();
      if (!plain.hasMatch(label) ||
          label.length < 2 ||
          label.length > maxBuiltInSpellingLength) {
        continue;
      }
      final text = label.toUpperCase();
      final letterIds = [
        for (final character in text.split('')) letterIdByCharacter[character],
      ];
      if (letterIds.contains(null) || !seen.add(text)) continue;
      words.add(
        LearningWord(
          id: 'sign_${sign.id}',
          text: label,
          normalizedText: text,
          letterIds: List.unmodifiable(letterIds.cast<String>()),
          language: 'ASL',
          difficulty: text.length,
          isActive: true,
        ),
      );
    }
    return words;
  }

  Future<List<LearningWord>> eligibleWords(
    String uid, {
    String? language,
  }) async {
    final config = await loadConfig();
    final wordSnapshot = await _words.where('isActive', isEqualTo: true).get();
    final progress = await _loadProgress(uid);
    return _eligible(wordSnapshot, progress, config, language);
  }

  List<LearningWord> _eligible(
    QuerySnapshot<Map<String, dynamic>> wordSnapshot,
    Map<String, LetterProgress> progress,
    LearningConfig config,
    String? language,
  ) {
    final wanted = language?.trim().toLowerCase();
    if (kDebugMode) _debugEligibility(wordSnapshot, progress, config, wanted);
    return wordSnapshot.docs
        .map((doc) => LearningWord.fromMap(doc.id, doc.data()))
        .where(
          (word) =>
              wanted == null || word.language.trim().toLowerCase() == wanted,
        )
        .where(
          (word) => word.isEligible(
            progressByLetterId: progress,
            spellingEligibilityThreshold: config.spellingEligibilityThreshold,
          ),
        )
        .toList(growable: false);
  }

  Future<void> recordLetterAttempt({
    required String uid,
    required String exerciseType,
    required String letterId,
    required bool isCorrect,
  }) {
    if (exerciseType.trim().isEmpty) {
      throw ArgumentError.value(
        exerciseType,
        'exerciseType',
        'An exercise type is required.',
      );
    }
    if (letterId.trim().isEmpty) {
      throw ArgumentError.value(
        letterId,
        'letterId',
        'A letter document ID is required.',
      );
    }
    return _recordAttempt(
      uid: uid,
      attempt: {
        'exerciseType': exerciseType,
        'letterIds': [letterId],
        'isCorrect': isCorrect,
      },
      results: [LetterAttemptResult(letterId: letterId, isCorrect: isCorrect)],
    );
  }

  Future<void> recordSpellingAttempt({
    required String uid,
    required String wordId,
    required List<LetterAttemptResult> letterResults,
  }) {
    if (wordId.trim().isEmpty) {
      throw ArgumentError.value(
        wordId,
        'wordId',
        'A word document ID is required.',
      );
    }
    if (letterResults.isEmpty) {
      throw ArgumentError.value(
        letterResults,
        'letterResults',
        'At least one letter result is required.',
      );
    }
    if (letterResults.any((result) => result.letterId.trim().isEmpty)) {
      throw ArgumentError.value(
        letterResults,
        'letterResults',
        'Every result must include a letter document ID.',
      );
    }
    return _recordAttempt(
      uid: uid,
      attempt: {
        'exerciseType': 'spelling',
        'wordId': wordId,
        'letterResults': letterResults.map((result) => result.toMap()).toList(),
      },
      results: letterResults,
      isWordSpelling: true,
    );
  }

  Future<void> recordLetterMatchingAttempt({
    required String uid,
    required List<LetterAttemptResult> letterResults,
  }) {
    if (letterResults.isEmpty) {
      throw ArgumentError.value(
        letterResults,
        'letterResults',
        'At least one letter result is required.',
      );
    }
    if (letterResults.any((result) => result.letterId.trim().isEmpty)) {
      throw ArgumentError.value(
        letterResults,
        'letterResults',
        'Every result must include a letter document ID.',
      );
    }
    return _recordAttempt(
      uid: uid,
      attempt: {
        'exerciseType': 'focused_practice_multi_letter_matching',
        'letterIds': letterResults.map((result) => result.letterId).toList(),
        'letterResults': letterResults.map((result) => result.toMap()).toList(),
      },
      results: letterResults,
    );
  }

  Future<void> _recordAttempt({
    required String uid,
    required Map<String, Object> attempt,
    required List<LetterAttemptResult> results,
    bool isWordSpelling = false,
  }) async {
    final progressCollection = _userCollection(uid);
    final attemptCollection = _firestore
        .collection('users')
        .doc(uid)
        .collection('attempts');
    final attemptDocument = attemptCollection.doc();
    final profileDocument = _firestore.collection('users').doc(uid);
    final configDocument = _configDocument;
    final isCorrect = results.every((result) => result.isCorrect);
    // A fully correct word is the final test toward mastering its letters.
    final spelledWord = isWordSpelling && isCorrect;
    final progressDocuments = {
      for (final result in results)
        result.letterId: progressCollection.doc(result.letterId),
    };

    await _firestore.runTransaction((transaction) async {
      final configSnapshot = await transaction.get(configDocument);
      final configData = configSnapshot.data();
      if (configData == null) {
        throw StateError(
          'Firestore document learningConfig/default is missing.',
        );
      }
      final config = LearningConfig.fromMap(configData);

      final snapshots = <String, DocumentSnapshot<Map<String, dynamic>>>{};
      for (final entry in progressDocuments.entries) {
        snapshots[entry.key] = await transaction.get(entry.value);
      }
      if (isCorrect) {
        final profileSnapshot = await transaction.get(profileDocument);
        if (!profileSnapshot.exists) {
          throw StateError('User profile does not exist for XP award.');
        }
      }

      final resultsByLetter = <String, List<bool>>{};
      for (final result in results) {
        resultsByLetter
            .putIfAbsent(result.letterId, () => [])
            .add(result.isCorrect);
      }

      for (final entry in progressDocuments.entries) {
        final snapshot = snapshots[entry.key]!;
        final current = snapshot.data() == null
            ? const LetterProgress.empty()
            : LetterProgress.fromMap(snapshot.data()!);
        final updated = current.applyResults(
          resultsByLetter[entry.key]!,
          masteryThreshold: config.masteryThreshold,
          spelledWord: spelledWord,
        );
        transaction.set(entry.value, {
          'masteryScore': updated.masteryScore,
          'totalAttempts': updated.totalAttempts,
          'correctAttempts': updated.correctAttempts,
          'incorrectAttempts': updated.incorrectAttempts,
          'wordsSpelled': updated.wordsSpelled,
          'lastPracticedAt': FieldValue.serverTimestamp(),
          'updatedAt': FieldValue.serverTimestamp(),
        });
      }

      transaction.set(attemptDocument, {
        ...attempt,
        'isCorrect': isCorrect,
        'xpEarned': isCorrect ? xpPerCorrectExercise : 0,
        'createdAt': FieldValue.serverTimestamp(),
      });
      if (isCorrect) {
        transaction.update(profileDocument, {
          'exp': FieldValue.increment(xpPerCorrectExercise),
          'updatedAt': FieldValue.serverTimestamp(),
        });
      }
    });
  }

  /// Debug builds only: says why words are or aren't offered for spelling.
  void _debugEligibility(
    QuerySnapshot<Map<String, dynamic>> wordSnapshot,
    Map<String, LetterProgress> progress,
    LearningConfig config,
    String? wanted,
  ) {
    final lines = <String>[
      '[spelling] ${wordSnapshot.docs.length} active word docs, '
          'language "$wanted", threshold ${config.spellingEligibilityThreshold}, '
          'progress ids: ${progress.keys.take(8).join(', ')}'
          '${progress.length > 8 ? '...' : ''}',
    ];
    for (final doc in wordSnapshot.docs.take(10)) {
      final LearningWord word;
      try {
        word = LearningWord.fromMap(doc.id, doc.data());
      } on FormatException catch (error) {
        lines.add('  ${doc.id}: unreadable ($error) ${doc.data()}');
        continue;
      }
      final low = [
        for (final id in word.letterIds)
          if ((progress[id]?.masteryScore ?? 0) <
              config.spellingEligibilityThreshold)
            '$id=${progress[id]?.masteryScore ?? 'missing'}',
      ];
      final languageOk =
          wanted == null || word.language.trim().toLowerCase() == wanted;
      lines.add(
        '  ${doc.id} "${word.text}" lang=${word.language}'
        '${languageOk ? '' : ' (WRONG LANGUAGE)'} letterIds=${word.letterIds}'
        '${word.letterIds.isEmpty ? ' (NO LETTERS)' : ''}'
        '${low.isEmpty ? '' : ' too low: $low'}',
      );
    }
    debugPrint(lines.join('\n'));
  }

  Future<Map<String, LetterProgress>> _loadProgress(String uid) async {
    final snapshot = await _userCollection(uid).get();
    return {
      for (final doc in snapshot.docs)
        doc.id: LetterProgress.fromMap(doc.data()),
    };
  }
}
