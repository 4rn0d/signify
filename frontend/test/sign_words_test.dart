import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:frontend/models/sign_words.dart';

void main() {
  test('covers every class of the word model card exactly once', () {
    final card = File('../model/models/aslc_gru_rtmpose.meta.json');
    final classes = (jsonDecode(card.readAsStringSync())['classes'] as List)
        .cast<String>();
    final glosses = [for (final word in signWords) ...word.glosses];

    expect(glosses.toSet().length, glosses.length, reason: 'duplicate gloss');
    expect(glosses.toSet(), classes.toSet());
  });

  test('labels are unique', () {
    final labels = signWords.map((word) => word.label).toList();
    expect(labels.toSet().length, labels.length);
  });

  test('variants of a word all match it', () {
    final bed = signWordForGloss('BED1')!;
    expect(bed.label, 'Bed');
    expect(bed.matches('BED2'), isTrue);
    expect(bed.matches('BOOK'), isFalse);
    expect(bed.matches(null), isFalse);
    expect(labelForGloss('W.H.A.T'), 'What');
    expect(labelForGloss('UNKNOWN9'), 'UNKNOWN9');
  });
}
