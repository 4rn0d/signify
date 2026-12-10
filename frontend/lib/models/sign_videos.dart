import 'sign_words.dart';

/// Reference videos for the whole-word signs: the ASL-LEX 2.0 video of each
/// sign, played from ASL-LEX's own YouTube channel (asl-lex.org).
///
/// The videos are (c) ASL-LEX.org: they are embedded with YouTube's player,
/// never downloaded or bundled into the app. Credit: Caselli et al. (2017),
/// Sehyr et al. (2021), ASL-LEX 2.0.
///
/// Built from ASL-LEX's sign_props.json ("YouTube Video"), matching each
/// ASL Citizen gloss to its ASL-LEX entry (BED1 -> bed, EAT2 -> eat_2...).
/// Glosses with no entry here have no video yet:
///   - BED2, CITY2, HOLD2, MONEY2, PET2, POINTINDEX, TEACH2, THINKPONDER,
///     WOMAN2, LIGHT: ASL-LEX 2.0 additions with no YouTube copy (their Vimeo
///     copy only plays on asl-lex.org).
///   - NIGHT2: ASL-LEX has a single "night"; whether it is the variant the
///     model learned is unchecked. Compare its ASL-LEX code with the ASL
///     Citizen metadata before adding it.
const signVideoIds = <String, String>{
  'ALWAYS': '25_uzIDXGfI', // ASL-LEX always
  'BATHROOM': '7BMYbLyPhik', // ASL-LEX bathroom
  'BED1': 'Ys8vAtbzXkI', // ASL-LEX bed
  'BETTER': 'ez2XyFCOFWg', // ASL-LEX better
  'BOOK': 'zTbB4ePo8U8', // ASL-LEX book
  'BOY': 'AARv3jPVNuM', // ASL-LEX boy
  'BRING': 'TL8zEHfOWAw', // ASL-LEX bring
  'CAR': '5qul0MrntBA', // ASL-LEX car
  'CATEGORY': 'bbTGA0uRal4', // ASL-LEX category
  'CHANGE': 'v-WCiH1So5g', // ASL-LEX change
  'COFFEE': 'A04Kg3l9NMg', // ASL-LEX coffee
  'DEAF1': 'F8HRR27YkWk', // ASL-LEX deaf_1
  'DODO': 'Dwi5dg16ww0', // ASL-LEX do_do
  'DOG1': 'sl-Q8WC5Duk', // ASL-LEX dog
  'DONTKNOW': 'oZXxk_bfzhg', // ASL-LEX dont_know
  'DONTLIKE': 'URxcAR4ykHg', // ASL-LEX dont_like
  'DOOR': 'CKfmECK5F5E', // ASL-LEX door
  'DRINK1': '8YYZ4K7y4TY', // ASL-LEX drink
  'EAT1': '4kLR8NTGl6A', // ASL-LEX eat_1
  'EAT2': 'Vpxn64h1ps8', // ASL-LEX eat_2
  'FATHER': '_n9OgcmpupQ', // ASL-LEX father
  'FINE1': 'LXXzjo4T-Oo', // ASL-LEX fine_1
  'FINE2': 'YNmO2xR0j3o', // ASL-LEX fine_2
  'FRIDAY': 'WNlpIeNKlyU', // ASL-LEX friday
  'FRIEND': '6W1Z0ctb3_I', // ASL-LEX friend
  'GAS': '5kPZe_Nl-Ms', // ASL-LEX gas
  'GOOD': 'G-kwdii0mUs', // ASL-LEX good
  'HAVE': 'uEeTvhWTKXg', // ASL-LEX have
  'HE': '7t28TLjZCMY', // ASL-LEX he
  'HELLO': '2xAN2TCEl3w', // ASL-LEX hello
  'HELP': 'hN1SVYI-VCA', // ASL-LEX help
  'HOME': 'PKsb0i2ImDo', // ASL-LEX home
  'HOT': '7TVxOvV6I9I', // ASL-LEX hot
  'HUG': '-7_4bGj1aEg', // ASL-LEX hug
  'ILOVEYOU': 'UyWBV7N1sL4', // ASL-LEX I_love_you
  'INTERNET': 'oMyuQkCezLM', // ASL-LEX internet
  'INTERPRETER': 'CMNt6fsGD10', // ASL-LEX interpreter
  'LEARN': 'YSZVvM9gOJA', // ASL-LEX learn
  'LETMESEE': 'l-dTymgB4aQ', // ASL-LEX let_me_see
  'LIKE': 'alddePrU2nU', // ASL-LEX like
  'LOVE': 'vl120nkGjuQ', // ASL-LEX love
  'ME': 'EfGOBIh6p24', // ASL-LEX me
  'MILK1': 'oHeUYAlUDxo', // ASL-LEX milk
  'MONTH': 'bPIIiTEGg4E', // ASL-LEX month
  'MORE': 'dhNSaBAGjNg', // ASL-LEX more
  'MORNING': '841FRyfPmNk', // ASL-LEX morning
  'MOTHER': 'oAKBJmL9fdc', // ASL-LEX mother
  'MUST': 'jKJfSFA4cfA', // ASL-LEX must
  'MY': '1MtEx4u0NLM', // ASL-LEX my
  'NO': 'OLD2B_AWKbg', // ASL-LEX no
  'NOTHING1': '2XpMVupZTjQ', // ASL-LEX nothing
  'OHISEE': 'e3XaZEoCmv8', // ASL-LEX oh_I_see
  'OK': 's4Sll2eeeak', // ASL-LEX ok
  'ONE': 'OyPQjJIOp7c', // ASL-LEX one
  'PAPER': 'iBGz2xupHrQ', // ASL-LEX paper
  'PARENTS': 'oavjPmGASo8', // ASL-LEX parents
  'PICTURE': 'IIB42sfcbcU', // ASL-LEX picture
  'PLEASE': '51ue8u5P4XE', // ASL-LEX please
  'READ': 'wraSpLxFFg8', // ASL-LEX read
  'READY': 'nEWw8cWTk_E', // ASL-LEX ready
  'SCHOOL': 'pcLjg4Htja0', // ASL-LEX school
  'SEE': 'eqGXK4IWQEI', // ASL-LEX see
  'SHOP1': '5SxKmYhvoCg', // ASL-LEX shop_1
  'SHOULD': 'nadcZm51vLQ', // ASL-LEX should
  'SLEEP': 'Y_u0FbcSDqg', // ASL-LEX sleep
  'SOON1': 'lq1zsQaUt1M', // ASL-LEX soon_1
  'TECHNOLOGY': 't_ZraUG0vcM', // ASL-LEX technology
  'THANKYOU': 'FKPYMX_2DH4', // ASL-LEX thank_you
  'THIS/IT': 'CHiwh0pXlJE', // ASL-LEX this/it
  'THREE': 'cUW8OemCYKM', // ASL-LEX three
  'TIME': 's_ACmRZ7beQ', // ASL-LEX time
  'TIRED': 'fD1CYI_YQnM', // ASL-LEX tired
  'TODAY': 'saDDw4sQwwg', // ASL-LEX today
  'TOMORROW': 'KTKNG5YTzek', // ASL-LEX tomorrow
  'UNDERSTAND': 'luu03J48-80', // ASL-LEX understand
  'W.H.A.T': '9HZfDSIqUes', // ASL-LEX W.H.A.T
  'WALK1': 'vgNyWlMnIZc', // ASL-LEX walk
  'WANT1': 'T58Rr2RgNQA', // ASL-LEX want
  'WATER': '8qSgT2kqWhs', // ASL-LEX water
  'WEWILLSEE': '543wkuhbobA', // ASL-LEX we_will_see
  'WHAT2': 'nqOKBNE3b-k', // ASL-LEX what_2
  'WHERE': 'gUgf1mZRR0Q', // ASL-LEX where
  'WHO': 'kC8WTUzcqnc', // ASL-LEX who
  'WHY': 'YEpwDybd1mU', // ASL-LEX why
  'WILL': 'M1ptTSlRElc', // ASL-LEX will
  'WORK': 'Mgwf9e2GFsU', // ASL-LEX work
  'YES': 'SrBVbFfSlGs', // ASL-LEX yes
  'YOU': 'tasXjNPUwZc', // ASL-LEX you
  'YOUR': 'GJP8jxeTRZU', // ASL-LEX your
};

/// ASL-LEX clips are 1-2 s long: at full speed the sign is over before it
/// can be followed, so the players slow them down.
const signVideoSpeed = 0.5;

/// Where to credit the videos in the UI.
const signVideoCredit = 'Video: ASL-LEX (asl-lex.org)';

extension SignWordVideos on SignWord {
  /// This word's reference videos, one per way of signing it that has one.
  List<String> get videoIds => [
    for (final gloss in glosses) ?signVideoIds[gloss],
  ];
}
