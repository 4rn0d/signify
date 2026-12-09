/// The whole-word signs the sign server recognizes (POST /word).
///
/// The server answers with ASL Citizen glosses, the class names of
/// model/models/aslc_gru_rtmpose.meta.json ("BED1", "DONTKNOW", "THIS/IT"...).
/// This file turns them into words a learner reads. Keep [signWords] in sync
/// with the model card's `classes` when the word model is retrained:
/// test/sign_words_test.dart checks that every gloss appears exactly once.
///
/// A numbered gloss is one way of signing a word (BED1 and BED2 are two
/// different signs for "bed"). Those that share a word are grouped, and either
/// one counts as a correct answer.
class SignWord {
  const SignWord(this.label, this.glosses, {this.hint});

  /// What the learner reads, e.g. "Don't know".
  final String label;

  /// The server's class names for this word: more than one when the model
  /// knows several ways of signing it.
  final List<String> glosses;

  /// A short note when the label alone is ambiguous.
  final String? hint;

  /// A stable key for routes, tests and storage.
  String get id => glosses.first;

  bool matches(String? gloss) => gloss != null && glosses.contains(gloss);
}

const signWords = <SignWord>[
  SignWord('Always', ['ALWAYS']),
  SignWord('Bathroom', ['BATHROOM']),
  SignWord('Bed', ['BED1', 'BED2']),
  SignWord('Better', ['BETTER']),
  SignWord('Book', ['BOOK']),
  SignWord('Boy', ['BOY']),
  SignWord('Bring', ['BRING']),
  SignWord('Car', ['CAR']),
  SignWord('Category', ['CATEGORY']),
  SignWord('Change', ['CHANGE']),
  SignWord('City', ['CITY2']),
  SignWord('Coffee', ['COFFEE']),
  SignWord('Deaf', ['DEAF1']),
  SignWord('Do', ['DODO'], hint: 'as in "what to do?"'),
  SignWord('Dog', ['DOG1']),
  SignWord("Don't know", ['DONTKNOW']),
  SignWord("Don't like", ['DONTLIKE']),
  SignWord('Door', ['DOOR']),
  SignWord('Drink', ['DRINK1']),
  SignWord('Eat', ['EAT1', 'EAT2']),
  SignWord('Father', ['FATHER']),
  SignWord('Fine', ['FINE1', 'FINE2']),
  SignWord('Friday', ['FRIDAY']),
  SignWord('Friend', ['FRIEND']),
  SignWord('Gas', ['GAS']),
  SignWord('Good', ['GOOD']),
  SignWord('Have', ['HAVE']),
  SignWord('He', ['HE']),
  SignWord('Hello', ['HELLO']),
  SignWord('Help', ['HELP']),
  SignWord('Hold', ['HOLD2']),
  SignWord('Home', ['HOME']),
  SignWord('Hot', ['HOT']),
  SignWord('Hug', ['HUG']),
  SignWord('I love you', ['ILOVEYOU']),
  SignWord('Internet', ['INTERNET']),
  SignWord('Interpreter', ['INTERPRETER']),
  SignWord('Learn', ['LEARN']),
  SignWord('Let me see', ['LETMESEE']),
  SignWord('Light', ['LIGHT']),
  SignWord('Like', ['LIKE']),
  SignWord('Love', ['LOVE']),
  SignWord('Me', ['ME']),
  SignWord('Milk', ['MILK1']),
  SignWord('Money', ['MONEY2']),
  SignWord('Month', ['MONTH']),
  SignWord('More', ['MORE']),
  SignWord('Morning', ['MORNING']),
  SignWord('Mother', ['MOTHER']),
  SignWord('Must', ['MUST']),
  SignWord('My', ['MY']),
  SignWord('Night', ['NIGHT2']),
  SignWord('No', ['NO']),
  SignWord('Nothing', ['NOTHING1']),
  SignWord('Oh, I see', ['OHISEE']),
  SignWord('OK', ['OK']),
  SignWord('One', ['ONE']),
  SignWord('Paper', ['PAPER']),
  SignWord('Parents', ['PARENTS']),
  SignWord('Pet', ['PET2']),
  SignWord('Picture', ['PICTURE']),
  SignWord('Please', ['PLEASE']),
  SignWord('That / there', ['POINTINDEX'], hint: 'pointing with the index'),
  SignWord('Read', ['READ']),
  SignWord('Ready', ['READY']),
  SignWord('School', ['SCHOOL']),
  SignWord('See', ['SEE']),
  SignWord('Shop', ['SHOP1']),
  SignWord('Should', ['SHOULD']),
  SignWord('Sleep', ['SLEEP']),
  SignWord('Soon', ['SOON1']),
  SignWord('Teach', ['TEACH2']),
  SignWord('Technology', ['TECHNOLOGY']),
  SignWord('Thank you', ['THANKYOU']),
  SignWord('Think', ['THINKPONDER'], hint: 'as in "ponder"'),
  SignWord('This / it', ['THIS/IT']),
  SignWord('Three', ['THREE']),
  SignWord('Time', ['TIME']),
  SignWord('Tired', ['TIRED']),
  SignWord('Today', ['TODAY']),
  SignWord('Tomorrow', ['TOMORROW']),
  SignWord('Understand', ['UNDERSTAND']),
  SignWord('Walk', ['WALK1']),
  SignWord('Want', ['WANT1']),
  SignWord('Water', ['WATER']),
  SignWord("We'll see", ['WEWILLSEE']),
  SignWord('What', ['WHAT2', 'W.H.A.T']),
  SignWord('Where', ['WHERE']),
  SignWord('Who', ['WHO']),
  SignWord('Why', ['WHY']),
  SignWord('Will', ['WILL']),
  SignWord('Woman', ['WOMAN2']),
  SignWord('Work', ['WORK']),
  SignWord('Yes', ['YES']),
  SignWord('You', ['YOU']),
  SignWord('Your', ['YOUR']),
];

final Map<String, SignWord> _byGloss = {
  for (final word in signWords)
    for (final gloss in word.glosses) gloss: word,
};

/// The word a server gloss belongs to, or null for a gloss this app does not
/// know (a retrained model with new classes).
SignWord? signWordForGloss(String? gloss) => _byGloss[gloss];

/// How to show a server gloss: its word, or the raw gloss if unknown.
String labelForGloss(String gloss) => signWordForGloss(gloss)?.label ?? gloss;
