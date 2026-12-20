/* Langue de l'interface : français (source), anglais, arabe (droite à gauche).
 * Les signes restent en ASL, les glosses en anglais, et la traduction produite / la voix / la dictée
 * restent en anglais américain (langue des modèles). Seule l'interface change.
 * Fonctionnement : chaque texte affiché (nœuds texte, placeholder, title, aria-label, confirm) est
 * comparé au dictionnaire (texte français exact) puis aux règles pour les textes générés avec des
 * valeurs (nombres, noms). Un observateur retraduit ce que l'application affiche ensuite. */
(() => {
  // [français, anglais, arabe]
  const D = [
    ['1. Connexion du médecin', '1. Doctor sign-in', '1. تسجيل دخول الطبيب'],
    ['2. Patient et motif', '2. Patient and reason', '2. المريض وسبب الزيارة'],
    ['Connexion du médecin', 'Doctor sign-in', 'تسجيل دخول الطبيب'],
    ['Identifiant', 'Username', 'اسم المستخدم'],
    ['Mot de passe', 'Password', 'كلمة المرور'],
    ['Se connecter', 'Sign in', 'تسجيل الدخول'],
    ['Pas encore de compte ?', 'No account yet?', 'ليس لديك حساب بعد؟'],
    ['Créer un compte médecin', 'Create a doctor account', 'إنشاء حساب طبيب'],
    ['Nom complet *', 'Full name *', 'الاسم الكامل *'],
    ['Ex. : Dr Yasmine Benali', 'E.g. Dr Yasmine Benali', 'مثال: د. ياسمين بنعلي'],
    ['Spécialité', 'Specialty', 'التخصص'],
    ['Ex. : médecine générale', 'E.g. general practice', 'مثال: الطب العام'],
    ['Identifiant *', 'Username *', 'اسم المستخدم *'],
    ['3 à 40 caractères : lettres, chiffres, . _ -', '3 to 40 characters: letters, digits, . _ -', 'من 3 إلى 40 حرفًا: حروف، أرقام، . _ -'],
    ['Mot de passe *', 'Password *', 'كلمة المرور *'],
    ['8 caractères minimum', 'At least 8 characters', '8 أحرف على الأقل'],
    ['Confirmer le mot de passe *', 'Confirm password *', 'تأكيد كلمة المرور *'],
    ['Créer le compte', 'Create account', 'إنشاء الحساب'],
    ["← J'ai déjà un compte", '← I already have an account', '→ لدي حساب بالفعل'],
    ["Langue de l'interface", 'Interface language', 'لغة الواجهة'],
    ['Les comptes, dossiers patients et historiques restent sur cet ordinateur. Mots de passe stockés hachés (scrypt).', 'Accounts, patient records and histories stay on this computer. Passwords are stored hashed (scrypt).', 'تبقى الحسابات وملفات المرضى والسجلات على هذا الحاسوب. تُخزَّن كلمات المرور مُجزّأة (scrypt).'],
    ['Patient de la consultation', 'Patient for this consultation', 'مريض هذه الاستشارة'],
    ['Patient existant', 'Existing patient', 'مريض مسجَّل'],
    ['Nouveau patient', 'New patient', 'مريض جديد'],
    ['Rechercher par nom, prénom ou n° de dossier…', 'Search by last name, first name or file number…', 'ابحث بالاسم العائلي أو الشخصي أو رقم الملف…'],
    ['Nom *', 'Last name *', 'الاسم العائلي *'],
    ['Prénom *', 'First name *', 'الاسم الشخصي *'],
    ['Date de naissance *', 'Date of birth *', 'تاريخ الازدياد *'],
    ['Sexe', 'Sex', 'الجنس'],
    ['Femme', 'Female', 'أنثى'], ['Homme', 'Male', 'ذكر'], ['Autre', 'Other', 'آخر'],
    ['Téléphone *', 'Phone *', 'الهاتف *'],
    ['Ex. : +212 6 12 34 56 78', 'E.g. +212 6 12 34 56 78', 'مثال: 78 56 34 12 6 212+'],
    ['N° de dossier', 'File number', 'رقم الملف'],
    ["Attribué automatiquement à l'enregistrement", 'Assigned automatically when saved', 'يُمنح تلقائيًا عند التسجيل'],
    ['Allergies connues', 'Known allergies', 'الحساسية المعروفة'],
    ['Ex. : pénicilline', 'E.g. penicillin', 'مثال: البنسلين'],
    ['Antécédents / traitements en cours', 'Medical history / current treatments', 'السوابق المرضية / العلاجات الحالية'],
    ['Motif de la consultation *', 'Reason for consultation *', 'سبب الاستشارة *'],
    ['Ex. : maux de tête depuis 3 jours', 'E.g. headache for 3 days', 'مثال: صداع منذ 3 أيام'],
    ['Commencer la consultation', 'Start consultation', 'بدء الاستشارة'],
    ['Se déconnecter', 'Sign out', 'تسجيل الخروج'],
    ['Navigation principale', 'Main navigation', 'التنقل الرئيسي'],
    ['Tableau de bord', 'Dashboard', 'لوحة القيادة'],
    ['ASL → Texte / Voix', 'ASL to Text / Speech', 'لغة الإشارة ← نص / صوت'],
    ['Texte / Voix → ASL', 'Text / Speech to ASL', 'نص / صوت ← لغة الإشارة'],
    ['Vocabulaire médical', 'Medical Vocabulary', 'المفردات الطبية'],
    ['Historique des traductions', 'Translation History', 'سجل الترجمات'],
    ['Paramètres', 'Settings', 'الإعدادات'],
    ['Aide et à propos', 'Help & About', 'المساعدة وحول التطبيق'],
    ['Modèle : chargement…', 'Model: loading…', 'النموذج: جارٍ التحميل…'],
    ['Nouvelle consultation', 'New consultation', 'استشارة جديدة'],
    ['Déconnexion', 'Sign out', 'تسجيل الخروج'],
    ['Patient', 'Patient', 'المريض'],
    ['⚠ Prototype académique : ne remplace pas un interprète qualifié ni un dispositif médical certifié.', '⚠ Academic prototype: does not replace a qualified interpreter or a certified medical device.', '⚠ نموذج أكاديمي أولي: لا يعوّض مترجمًا مؤهلًا ولا جهازًا طبيًا معتمدًا.'],
    ['Communication médicale bidirectionnelle entre les personnes sourdes ou malentendantes qui signent en ASL et les soignants : reconnaissance des signes par caméra, traduction en texte et en voix, et avatar 3D qui rejoue des signes enregistrés par de vrais signeurs.', 'Two-way medical communication between deaf or hard-of-hearing people who sign in ASL and caregivers: camera sign recognition, translation to text and speech, and a 3D avatar replaying signs recorded by real signers.', 'تواصل طبي في الاتجاهين بين الأشخاص الصم أو ضعاف السمع الذين يستعملون لغة الإشارة الأمريكية ومقدّمي الرعاية: التعرف على الإشارات بالكاميرا، والترجمة إلى نص وصوت، وشخصية ثلاثية الأبعاد تعيد إشارات سجّلها أشخاص حقيقيون.'],
    ['Le patient signe face à la caméra ; le signe est reconnu, traduit en anglais et lu à voix haute.', 'The patient signs facing the camera; the sign is recognized, translated into English and read aloud.', 'يؤدي المريض الإشارة أمام الكاميرا؛ فيتم التعرف عليها وترجمتها إلى الإنجليزية وقراءتها بصوت عالٍ.'],
    ["Le soignant écrit ou dicte une phrase ; l'avatar 3D la signe au patient.", 'The caregiver types or dictates a sentence; the 3D avatar signs it to the patient.', 'يكتب مقدّم الرعاية جملة أو يمليها؛ فتؤديها الشخصية ثلاثية الأبعاد بالإشارة للمريض.'],
    ['État des composants', 'Component status', 'حالة المكوّنات'],
    ['Vérifier caméra et micro', 'Check camera and microphone', 'فحص الكاميرا والميكروفون'],
    ['Accès rapide', 'Quick access', 'وصول سريع'],
    ['✚ Vocabulaire médical', '✚ Medical vocabulary', '✚ المفردات الطبية'],
    ['↺ Historique', '↺ History', '↺ السجل'],
    ['⚙ Paramètres', '⚙ Settings', '⚙ الإعدادات'],
    ['? Aide', '? Help', '? المساعدة'],
    ['Consultation en cours', 'Current consultation', 'الاستشارة الجارية'],
    ['Terminer et changer de patient', 'End and change patient', 'إنهاء وتغيير المريض'],
    ['patient → soignant', 'patient → caregiver', 'المريض ← مقدّم الرعاية'],
    ['soignant → patient', 'caregiver → patient', 'مقدّم الرعاية ← المريض'],
    ['Mode de capture', 'Capture mode', 'وضع الالتقاط'],
    ['Signes isolés enchaînés, segmentés automatiquement', 'Chained isolated signs, segmented automatically', 'إشارات منفردة متتابعة، مقسّمة تلقائيًا'],
    ['Continu', 'Continuous', 'متواصل'],
    ['Un signe isolé, enregistré manuellement', 'One isolated sign, recorded manually', 'إشارة منفردة تُسجَّل يدويًا'],
    ['Enregistrement', 'Recording', 'تسجيل'],
    ['Épeler', 'Fingerspell', 'تهجئة'],
    ['Caméra arrêtée', 'Camera off', 'الكاميرا متوقفة'],
    ['Éléments détectés', 'Detected parts', 'العناصر المكتشفة'],
    ['Visage', 'Face', 'الوجه'], ['Main G', 'Left hand', 'اليد اليسرى'], ['Main D', 'Right hand', 'اليد اليمنى'], ['Épaules', 'Shoulders', 'الكتفان'],
    ['Démarrer la caméra', 'Start camera', 'تشغيل الكاميرا'],
    ['Arrêter la caméra', 'Stop camera', 'إيقاف الكاميرا'],
    ['● Enregistrer un signe', '● Record a sign', '● تسجيل إشارة'],
    ['■ Terminer', '■ Finish', '■ إنهاء'],
    ['Clore le signe en cours', 'Close the current sign', 'إنهاء الإشارة الجارية'],
    ['Fin du signe', 'End of sign', 'نهاية الإشارة'],
    ["Continu : signez face caméra, mains et épaules visibles. Le signe est reconnu quand vos mains redescendent ou s'immobilisent.", 'Continuous: sign facing the camera with hands and shoulders visible. The sign is recognized when your hands go down or stop moving.', 'متواصل: أدِّ الإشارة أمام الكاميرا مع ظهور اليدين والكتفين. يتم التعرف على الإشارة عندما تنزل يداك أو تتوقفان.'],
    ['Épeler : cliquez sur « Enregistrer », épelez le mot (nom, médicament…) lettre par lettre, puis cliquez à nouveau (12 s max).', 'Fingerspell: click “Record”, spell the word (name, drug…) letter by letter, then click again (12 s max).', 'تهجئة: انقر على «تسجيل»، تهجَّ الكلمة (اسم، دواء…) حرفًا حرفًا، ثم انقر مرة أخرى (12 ثانية كحد أقصى).'],
    ['Enregistrement : cliquez sur « Enregistrer un signe », signez, puis cliquez à nouveau.', 'Recording: click “Record a sign”, sign, then click again.', 'تسجيل: انقر على «تسجيل إشارة»، أدِّ الإشارة، ثم انقر مرة أخرى.'],
    ['Prêt', 'Ready', 'جاهز'],
    ["⚠ Signe incertain : il n'a pas été ajouté. Cliquez sur la bonne proposition pour corriger, ou répétez le signe. Confirmez toujours avec le patient.", '⚠ Uncertain sign: it was not added. Click the right suggestion to correct it, or repeat the sign. Always confirm with the patient.', '⚠ إشارة غير مؤكدة: لم تتم إضافتها. انقر على الاقتراح الصحيح للتصحيح، أو أعد الإشارة. تأكد دائمًا مع المريض.'],
    ['Phrase en cours', 'Current sentence', 'الجملة الجارية'],
    ['Retirer le dernier', 'Remove last', 'حذف الأخير'],
    ['Effacer', 'Clear', 'مسح'],
    ['Traduire et lire', 'Translate and read', 'ترجمة وقراءة'],
    ['Traduction', 'Translation', 'الترجمة'],
    ['La traduction anglaise apparaîtra ici.', 'The English translation will appear here.', 'ستظهر الترجمة الإنجليزية هنا.'],
    ['🔊 Répéter à voix haute', '🔊 Repeat aloud', '🔊 إعادة القراءة بصوت عالٍ'],
    ['Avatar prêt', 'Avatar ready', 'الشخصية جاهزة'],
    ['Avatar signeur', 'Signing avatar', 'الشخصية المؤدية للإشارات'],
    ["Avatar : en attente d'une phrase", 'Avatar: waiting for a sentence', 'الشخصية: في انتظار جملة'],
    ['Signe précédent', 'Previous sign', 'الإشارة السابقة'],
    ['Lecture / pause', 'Play / pause', 'تشغيل / إيقاف مؤقت'],
    ['▶ Lire', '▶ Play', '▶ تشغيل'],
    ['❚❚ Pause', '❚❚ Pause', '❚❚ إيقاف مؤقت'],
    ['Arrêter et revenir au début', 'Stop and go back to the start', 'إيقاف والعودة إلى البداية'],
    ['■ Stop', '■ Stop', '■ إيقاف'],
    ['Rejouer depuis le début', 'Replay from the start', 'إعادة التشغيل من البداية'],
    ['↻ Replay', '↻ Replay', '↻ إعادة'],
    ['Signe suivant', 'Next sign', 'الإشارة التالية'],
    ['Vitesse', 'Speed', 'السرعة'], ['Boucle', 'Loop', 'تكرار'], ['Vue', 'View', 'زاوية الرؤية'],
    ['Provenance des animations', 'Animation sources', 'مصدر الحركات'],
    ['Dictée (Chrome/Edge)', 'Dictation (Chrome/Edge)', 'الإملاء (Chrome/Edge)'],
    ['🎤 Dicter', '🎤 Dictate', '🎤 إملاء'],
    ['■ Arrêter', '■ Stop', '■ إيقاف'],
    ['Écoute…', 'Listening…', 'جارٍ الاستماع…'],
    ['Traduire en ASL', 'Translate to ASL', 'ترجمة إلى لغة الإشارة'],
    ['Texte original', 'Original text', 'النص الأصلي'],
    ['Signes ASL générés', 'Generated ASL signs', 'الإشارات المُنشأة'],
    ['Analyse mot par mot', 'Word-by-word analysis', 'تحليل كلمة بكلمة'],
    ['Phrases fréquentes', 'Frequent sentences', 'جمل متكررة'],
    ['Rechercher un signe…', 'Search for a sign…', 'ابحث عن إشارة…'],
    ['animé + reconnu', 'animated + recognized', 'متحركة + معروفة'],
    ["l'avatar sait le signer et la caméra le reconnaît ·", 'the avatar can sign it and the camera recognizes it ·', 'تؤديها الشخصية وتتعرف عليها الكاميرا ·'],
    ['animé', 'animated', 'متحركة'],
    ['avatar seulement ·', 'avatar only ·', 'الشخصية فقط ·'],
    ['reconnu', 'recognized', 'معروفة'],
    ['caméra seulement ·', 'camera only ·', 'الكاميرا فقط ·'],
    ['hors vocabulaire', 'out of vocabulary', 'خارج المفردات'],
    ['pas de signe dans les données : épelé ou reformulé (IA). Cliquer sur un signe animé pour le voir.', 'no sign in the data: fingerspelled or rephrased (AI). Click an animated sign to watch it.', 'لا توجد إشارة في البيانات: تُهجّى أو تُعاد صياغتها (ذكاء اصطناعي). انقر على إشارة متحركة لمشاهدتها.'],
    ['Phrases médicales préconfigurées', 'Preset medical sentences', 'جمل طبية جاهزة'],
    ["« Signer » : l'avatar traduit la phrase pour le patient. « Lire » : la phrase est affichée et lue à voix haute pour le soignant.", '“Sign”: the avatar translates the sentence for the patient. “Read”: the sentence is shown and read aloud for the caregiver.', '«إشارة»: تترجم الشخصية الجملة للمريض. «قراءة»: تُعرض الجملة وتُقرأ بصوت عالٍ لمقدّم الرعاية.'],
    ['▶ Signer', '▶ Sign', '▶ إشارة'], ['🔊 Lire', '🔊 Read', '🔊 قراءة'],
    ['Questions et consignes du soignant', "Caregiver's questions and instructions", 'أسئلة وتعليمات مقدّم الرعاية'],
    ['Réponses du patient', "Patient's answers", 'أجوبة المريض'],
    ['Tout le vocabulaire des modèles', 'Full model vocabulary', 'كل مفردات النماذج'],
    ['Session', 'Session', 'الجلسة'],
    ['Exporter (JSON)', 'Export (JSON)', 'تصدير (JSON)'],
    ['Supprimer la session', 'Delete session', 'حذف الجلسة'],
    ["🔒 L'historique est protégé par un code (Paramètres → Confidentialité).", '🔒 The history is protected by a code (Settings → Privacy).', '🔒 السجل محمي برمز (الإعدادات ← الخصوصية).'],
    ['Code', 'Code', 'الرمز'], ['Déverrouiller', 'Unlock', 'فتح القفل'], ['Code incorrect', 'Wrong code', 'رمز غير صحيح'],
    ['Date et heure', 'Date and time', 'التاريخ والوقت'], ['Sens', 'Direction', 'الاتجاه'], ['Message original', 'Original message', 'الرسالة الأصلية'],
    ['Aucune traduction dans cette session.', 'No translation in this session.', 'لا توجد ترجمة في هذه الجلسة.'],
    ['ASL → texte', 'ASL → text', 'إشارة ← نص'], ['Texte → ASL', 'Text → ASL', 'نص ← إشارة'],
    ['Relire à voix haute', 'Read aloud again', 'إعادة القراءة بصوت عالٍ'], ["Rejouer sur l'avatar", 'Replay on the avatar', 'إعادة التشغيل على الشخصية'],
    ['Supprimer cette traduction', 'Delete this translation', 'حذف هذه الترجمة'],
    ['Sessions antérieures (sans dossier patient)', 'Earlier sessions (no patient record)', 'جلسات سابقة (بدون ملف مريض)'],
    ['Compte médecin', 'Doctor account', 'حساب الطبيب'],
    ['Langues', 'Languages', 'اللغات'],
    ['Les signes restent en ASL quelle que soit la langue choisie. La traduction produite, la voix et la dictée restent en anglais américain (en-US), langue sur laquelle les modèles ont été entraînés.', 'Signs stay in ASL whatever the language. The produced translation, the voice and the dictation stay in American English (en-US), the language the models were trained on.', 'تبقى الإشارات بلغة الإشارة الأمريكية مهما كانت اللغة المختارة. وتبقى الترجمة الناتجة والصوت والإملاء بالإنجليزية الأمريكية (en-US)، وهي اللغة التي دُرّبت عليها النماذج.'],
    ['Caméra', 'Camera', 'الكاميرا'], ['Caméra utilisée', 'Camera in use', 'الكاميرا المستعملة'], ['Caméra par défaut', 'Default camera', 'الكاميرا الافتراضية'],
    ["Les noms des caméras s'affichent après une première autorisation (Tableau de bord → Vérifier).", 'Camera names appear after a first permission (Dashboard → Check).', 'تظهر أسماء الكاميرات بعد أول إذن (لوحة القيادة ← فحص).'],
    ['Les noms apparaissent après autorisation (Tableau de bord → Vérifier).', 'Names appear after permission (Dashboard → Check).', 'تظهر الأسماء بعد الإذن (لوحة القيادة ← فحص).'],
    ['Aucune caméra détectée.', 'No camera detected.', 'لم يتم اكتشاف أي كاميرا.'],
    ['Microphone', 'Microphone', 'الميكروفون'], ['Tester le micro', 'Test microphone', 'اختبار الميكروفون'], ['Arrêter le test', 'Stop test', 'إيقاف الاختبار'],
    ['Aucun micro détecté.', 'No microphone detected.', 'لم يتم اكتشاف أي ميكروفون.'],
    ['La dictée (Chrome / Edge) utilise le micro par défaut du système : le changer dans les paramètres son de Windows.', 'Dictation (Chrome / Edge) uses the system default microphone: change it in the Windows sound settings.', 'يستعمل الإملاء (Chrome / Edge) الميكروفون الافتراضي للنظام: غيّره من إعدادات الصوت في Windows.'],
    ['Synthèse vocale', 'Speech synthesis', 'تحويل النص إلى كلام'], ['Voix', 'Voice', 'الصوت'], ['Débit', 'Rate', 'السرعة'], ['Volume', 'Volume', 'مستوى الصوت'],
    ['Tester la voix', 'Test voice', 'اختبار الصوت'],
    ['Avatar', 'Avatar', 'الشخصية'], ['Vitesse par défaut', 'Default speed', 'السرعة الافتراضية'], ['Rejouer en boucle par défaut', 'Loop by default', 'التكرار افتراضيًا'],
    ['Affichage', 'Display', 'العرض'], ['Taille du texte', 'Text size', 'حجم النص'], ['Normale', 'Normal', 'عادي'], ['Grande', 'Large', 'كبير'], ['Très grande', 'Very large', 'كبير جدًا'],
    ['Contraste élevé', 'High contrast', 'تباين عالٍ'],
    ['Confidentialité', 'Privacy', 'الخصوصية'], ["Conservation de l'historique", 'History retention', 'مدة الاحتفاظ بالسجل'],
    ["Jusqu'à suppression manuelle", 'Until deleted manually', 'إلى غاية الحذف اليدوي'], ['1 jour', '1 day', 'يوم واحد'], ['7 jours', '7 days', '7 أيام'], ['30 jours', '30 days', '30 يومًا'],
    ["Code de verrouillage de l'historique", 'History lock code', 'رمز قفل السجل'], ['4 chiffres ou plus', '4 digits or more', '4 أرقام أو أكثر'],
    ['Définir', 'Set', 'تعيين'], ['Retirer', 'Remove', 'إزالة'],
    ["Supprimer l'historique de toutes mes consultations", 'Delete the history of all my consultations', 'حذف سجل كل استشاراتي'],
    ['🔒 Historique protégé par un code.', '🔒 History protected by a code.', '🔒 السجل محمي برمز.'],
    ["Aucun code : l'historique est accessible à toute personne utilisant ce poste.", 'No code: the history is accessible to anyone using this computer.', 'لا يوجد رمز: السجل متاح لكل من يستعمل هذا الحاسوب.'],
    ['Le code doit contenir au moins 4 chiffres.', 'The code must have at least 4 digits.', 'يجب أن يتكون الرمز من 4 أرقام على الأقل.'],
    ['Chaque médecin ne voit que ses patients et ses consultations. Tout est stocké uniquement sur cet ordinateur (dossier outputs/, jamais envoyé sur GitHub). Avec l\'IA Claude activée, les glosses et phrases traduites sont envoyées à Anthropic.', 'Each doctor only sees their own patients and consultations. Everything is stored only on this computer (outputs/ folder, never sent to GitHub). With Claude AI enabled, glosses and translated sentences are sent to Anthropic.', 'لا يرى كل طبيب إلا مرضاه واستشاراته. يُخزَّن كل شيء على هذا الحاسوب فقط (مجلد outputs/، ولا يُرسل أبدًا إلى GitHub). عند تفعيل الذكاء الاصطناعي Claude، تُرسل الإشارات المكتوبة والجمل المترجمة إلى Anthropic.'],
    ['Consultation en cours :', 'Current consultation:', 'الاستشارة الجارية:'],
    ["La consultation est clôturée et son historique reste rattaché au dossier du patient. La déconnexion arrête la caméra et revient à l'écran de connexion (jeton de session expiré après 12 h).", "The consultation is closed and its history stays attached to the patient's record. Signing out stops the camera and returns to the sign-in screen (session token expires after 12 h).", 'تُغلق الاستشارة ويبقى سجلها مرتبطًا بملف المريض. يؤدي تسجيل الخروج إلى إيقاف الكاميرا والعودة إلى شاشة الدخول (تنتهي صلاحية الجلسة بعد 12 ساعة).'],
    ['Présentation', 'Overview', 'تقديم'],
    ['ASL Medical Translator aide un patient qui signe en ASL et un soignant anglophone à se comprendre pendant une consultation. Deux modes :', 'ASL Medical Translator helps a patient who signs in ASL and an English-speaking caregiver understand each other during a consultation. Two modes:', 'يساعد ASL Medical Translator مريضًا يستعمل لغة الإشارة الأمريكية ومقدّم رعاية ناطقًا بالإنجليزية على التفاهم خلال الاستشارة. وضعان:'],
    ['(patient → soignant) et', '(patient → caregiver) and', '(المريض ← مقدّم الرعاية) و'],
    ['(soignant → patient). Chaque traduction est conservée dans l\'historique de la consultation.', '(caregiver → patient). Every translation is kept in the consultation history.', '(مقدّم الرعاية ← المريض). تُحفظ كل ترجمة في سجل الاستشارة.'],
    ['Bien se placer devant la caméra', 'Positioning in front of the camera', 'التموضع الجيد أمام الكاميرا'],
    ["Cadrez du haut de la tête jusqu'à la taille : visage, épaules et les deux mains visibles.", 'Frame from the top of the head to the waist: face, shoulders and both hands visible.', 'اجعل الإطار من أعلى الرأس إلى الخصر: الوجه والكتفان واليدان ظاهرة.'],
    ['Lumière de face, pas de fenêtre derrière vous ; fond uni si possible.', 'Light from the front, no window behind you; plain background if possible.', 'إضاءة من الأمام، بدون نافذة خلفك؛ وخلفية موحدة إن أمكن.'],
    ['Asseyez-vous à environ 1 m de la caméra ; les voyants Visage / Main G / Main D / Épaules passent au vert.', 'Sit about 1 m from the camera; the Face / Left hand / Right hand / Shoulders indicators turn green.', 'اجلس على بعد متر تقريبًا من الكاميرا؛ فتتحول مؤشرات الوجه / اليد اليسرى / اليد اليمنى / الكتفين إلى الأخضر.'],
    ['Entre deux signes, redescendez les mains ou marquez une courte pause.', 'Between two signs, lower your hands or pause briefly.', 'بين إشارتين، أنزل يديك أو توقف قليلًا.'],
    ['Guide : ASL → Texte / Voix', 'Guide: ASL to Text / Speech', 'دليل: لغة الإشارة ← نص / صوت'],
    ['Démarrez la caméra. Choisissez', 'Start the camera. Choose', 'شغّل الكاميرا. اختر'],
    ['(signes enchaînés),', '(chained signs),', '(إشارات متتابعة)،'], ['(un signe) ou', '(one sign) or', '(إشارة واحدة) أو'],
    ['(nom, médicament, lettre par lettre).', '(name, drug, letter by letter).', '(اسم، دواء، حرفًا حرفًا).'],
    ["Chaque signe reconnu s'ajoute à la phrase, avec son score de confiance. Un signe incertain n'est pas ajouté : cliquez sur la bonne proposition ou répétez-le.", 'Each recognized sign is added to the sentence with its confidence score. An uncertain sign is not added: click the right suggestion or repeat it.', 'تُضاف كل إشارة معروفة إلى الجملة مع درجة الثقة. لا تُضاف الإشارة غير المؤكدة: انقر على الاقتراح الصحيح أو أعدها.'],
    ['« Traduire et lire » produit la phrase anglaise et la lit à voix haute ; « Répéter » la relit.', '“Translate and read” produces the English sentence and reads it aloud; “Repeat” reads it again.', '«ترجمة وقراءة» تُنتج الجملة الإنجليزية وتقرؤها بصوت عالٍ؛ و«إعادة» تعيد قراءتها.'],
    ['Guide : Texte / Voix → ASL', 'Guide: Text / Speech to ASL', 'دليل: نص / صوت ← لغة الإشارة'],
    ['Écrivez la phrase en anglais ou cliquez sur « Dicter » (Chrome / Edge).', 'Type the sentence in English or click “Dictate” (Chrome / Edge).', 'اكتب الجملة بالإنجليزية أو انقر على «إملاء» (Chrome / Edge).'],
    ["« Traduire en ASL » affiche les signes générés et l'avatar les joue. Play, Pause, Stop et Replay contrôlent l'animation.", '“Translate to ASL” shows the generated signs and the avatar plays them. Play, Pause, Stop and Replay control the animation.', '«ترجمة إلى لغة الإشارة» تعرض الإشارات المُنشأة وتؤديها الشخصية. وتتحكم أزرار التشغيل والإيقاف المؤقت والإيقاف والإعادة في الحركة.'],
    ['Les mots sans signe disponible sont signalés en rouge : épelez-les, montrez-les ou écrivez-les.', 'Words with no available sign are shown in red: fingerspell, show or write them.', 'تظهر الكلمات التي لا إشارة لها باللون الأحمر: تهجَّها أو أشر إليها أو اكتبها.'],
    ['Ce que fait le système, niveau par niveau', 'What the system does, level by level', 'ما يقوم به النظام، مستوى بمستوى'],
    ['Signes isolés', 'Isolated signs', 'الإشارات المنفردة'],
    [': un réseau TCN classe chaque signe parmi 259 à partir des points du corps (MediaPipe Holistic).', ': a TCN network classifies each sign among 259 from body landmarks (MediaPipe Holistic).', ': تصنّف شبكة TCN كل إشارة من بين 259 انطلاقًا من نقاط الجسم (MediaPipe Holistic).'],
    ['Séquences de signes', 'Sign sequences', 'تسلسلات الإشارات'],
    [": le flux continu est découpé aux pauses des mains, puis chaque segment est reconnu ; la suite de glosses est convertie en anglais par règles, ou par Claude qui choisit l'interprétation la plus plausible parmi les candidats réellement reconnus.", ': the continuous stream is cut at hand pauses, then each segment is recognized; the gloss sequence is converted to English by rules, or by Claude, which picks the most plausible reading among the candidates actually recognized.', ': يُقطّع التدفق المتواصل عند توقف اليدين، ثم يُتعرّف على كل مقطع؛ وتُحوَّل سلسلة الإشارات المكتوبة إلى الإنجليزية بالقواعد، أو بواسطة Claude الذي يختار التفسير الأرجح من بين المرشحين المعروفين فعلًا.'],
    ['Génération de phrases ASL', 'ASL sentence generation', 'توليد جمل بلغة الإشارة'],
    [": la phrase anglaise est réordonnée en glosses ASL (règles ou Claude), puis l'avatar enchaîne les enregistrements réels de chaque signe. Pas de grammaire ASL complète (espace de signation, expressions faciales grammaticales).", ': the English sentence is reordered into ASL glosses (rules or Claude), then the avatar chains the real recordings of each sign. No full ASL grammar (signing space, grammatical facial expressions).', ': يُعاد ترتيب الجملة الإنجليزية في شكل إشارات مكتوبة (بالقواعد أو بواسطة Claude)، ثم تسلسل الشخصية التسجيلات الحقيقية لكل إشارة. لا توجد قواعد كاملة للغة الإشارة (فضاء الإشارة، تعابير الوجه النحوية).'],
    ['Limites', 'Limitations', 'الحدود'], ['Vocabulaire limité :', 'Limited vocabulary:', 'مفردات محدودة:'],
    ['. Les termes absents sont listés dans Vocabulaire médical.', '. Missing terms are listed in Medical Vocabulary.', '. الكلمات الغائبة مذكورة في المفردات الطبية.'],
    ["L'avatar rejoue les mains, les doigts, les bras, le haut du corps et les mouvements du visage enregistrés (bouche, clignements, sourcils, sourire) ; la grammaire faciale de l'ASL n'est pas modélisée en tant que telle, et l'avatar n'épelle pas encore.", 'The avatar replays the recorded hands, fingers, arms, upper body and face movements (mouth, blinks, eyebrows, smile); ASL facial grammar is not modeled as such, and the avatar does not fingerspell yet.', 'تعيد الشخصية حركات اليدين والأصابع والذراعين وأعلى الجسم والوجه المسجلة (الفم، الرمش، الحاجبان، الابتسامة)؛ ولا تُنمذَج قواعد الوجه في لغة الإشارة بحد ذاتها، ولا تتهجى الشخصية بعد.'],
    ['Pronoms (pointage), nombres et doses : à montrer ou à écrire.', 'Pronouns (pointing), numbers and doses: show or write them.', 'الضمائر (الإشارة باليد) والأرقام والجرعات: تُعرض أو تُكتب.'],
    ["Outil d'aide à la communication : toute information médicale importante doit être confirmée avec le patient.", 'Communication aid: any important medical information must be confirmed with the patient.', 'أداة مساعدة على التواصل: يجب تأكيد كل معلومة طبية مهمة مع المريض.'],
    ['Reconnaissance des signes', 'Sign recognition', 'التعرف على الإشارات'], ['Épellation (fingerspelling)', 'Fingerspelling', 'التهجئة بالأصابع'],
    ['IA Claude', 'Claude AI', 'الذكاء الاصطناعي Claude'],
    ['Traduction probabiliste par Claude (API Anthropic) : les glosses et phrases sont envoyées à Anthropic', 'Probabilistic translation by Claude (Anthropic API): glosses and sentences are sent to Anthropic', 'ترجمة احتمالية بواسطة Claude (واجهة Anthropic): تُرسل الإشارات المكتوبة والجمل إلى Anthropic'],
    ["Utiliser l'IA Claude pour traduire", 'Use Claude AI to translate', 'استعمال Claude للترجمة'],
    ['Technologies utilisées', 'Technologies used', 'التقنيات المستعملة'],
    ['MediaPipe Holistic : points du visage, des mains et du corps.', 'MediaPipe Holistic: face, hand and body landmarks.', 'MediaPipe Holistic: نقاط الوجه واليدين والجسم.'],
    ["PyTorch : TCN de reconnaissance (entraîné sur GPU Kaggle, données Google ISLR + signes médicaux) et modèle CTC d'épellation (Google ASL Fingerspelling).", 'PyTorch: recognition TCN (trained on Kaggle GPU, Google ISLR data + medical signs) and CTC fingerspelling model (Google ASL Fingerspelling).', 'PyTorch: شبكة TCN للتعرف (دُرّبت على وحدة GPU في Kaggle، بيانات Google ISLR + إشارات طبية) ونموذج CTC للتهجئة (Google ASL Fingerspelling).'],
    ['Three.js : avatar 3D animé à partir des enregistrements de vrais signeurs.', 'Three.js: 3D avatar animated from recordings of real signers.', 'Three.js: شخصية ثلاثية الأبعاد تتحرك انطلاقًا من تسجيلات أشخاص حقيقيين.'],
    ['Web Speech API : synthèse vocale et dictée dans le navigateur.', 'Web Speech API: speech synthesis and dictation in the browser.', 'Web Speech API: تحويل النص إلى كلام والإملاء في المتصفح.'],
    ['Claude (API Anthropic) : traduction probabiliste, en option.', 'Claude (Anthropic API): probabilistic translation, optional.', 'Claude (واجهة Anthropic): ترجمة احتمالية، اختيارية.'],
    ["Python / Starlette : serveur local ; aucune donnée n'est envoyée ailleurs sans l'IA.", 'Python / Starlette: local server; no data is sent elsewhere without the AI.', 'Python / Starlette: خادم محلي؛ لا تُرسل أي بيانات إلى مكان آخر بدون الذكاء الاصطناعي.'],
    // textes générés par l'application
    ['Modèle absent', 'Model missing', 'النموذج غير موجود'],
    ['Signes', 'Signs', 'الإشارات'], ['signes', 'signs', 'إشارات'], ['macro-F1 test', 'test macro-F1', 'macro-F1 الاختبار'], ['architecture', 'architecture', 'البنية'],
    ["Architecture retenue sur la meilleure macro-F1 de validation, entre LSTM, GRU, TCN et Transformer. Test sur des signeurs absents de l'entraînement.", 'Architecture chosen on the best validation macro-F1 among LSTM, GRU, TCN and Transformer. Tested on signers absent from training.', 'اختيرت البنية حسب أفضل macro-F1 في التحقق، من بين LSTM وGRU وTCN وTransformer. اختُبرت على أشخاص لم يشاركوا في التدريب.'],
    ['Sous-ensemble', 'Subset', 'المجموعة الفرعية'], ['Global', 'Overall', 'إجمالي'], ['Quotidien (GISLR)', 'Everyday (GISLR)', 'يومي (GISLR)'], ['Médical', 'Medical', 'طبي'],
    ['score test', 'test score', 'نتيجة الاختبار'], ['erreur / caractère', 'error / character', 'الخطأ / حرف'], ['phrases test', 'test phrases', 'جمل الاختبار'],
    ['Inactive', 'Inactive', 'غير مفعّل'], ['Active ·', 'Active ·', 'مفعّل ·'],
    ['1 signe prêt', '1 sign ready', 'إشارة واحدة جاهزة'],
    ['Session expirée : reconnectez-vous.', 'Session expired: please sign in again.', 'انتهت الجلسة: يرجى تسجيل الدخول من جديد.'],
    ['Vous êtes déconnecté(e).', 'You are signed out.', 'تم تسجيل خروجك.'],
    ['Caméra active', 'Camera on', 'الكاميرا تعمل'], ['En attente des mains', 'Waiting for hands', 'في انتظار اليدين'],
    ['Éclairage insuffisant : ajoutez de la lumière face à vous.', 'Lighting too low: add light in front of you.', 'إضاءة غير كافية: أضف ضوءًا أمامك.'],
    ['Visage non détecté : placez-vous face à la caméra.', 'Face not detected: face the camera.', 'لم يتم اكتشاف الوجه: قف أمام الكاميرا.'],
    ['Épaules hors cadre : reculez un peu.', 'Shoulders out of frame: move back a little.', 'الكتفان خارج الإطار: تراجع قليلًا.'],
    ['Mains non détectées : levez les mains dans le cadre pour signer.', 'Hands not detected: raise your hands into the frame to sign.', 'لم يتم اكتشاف اليدين: ارفع يديك داخل الإطار لأداء الإشارة.'],
    ['Signe en cours…', 'Signing…', 'إشارة جارية…'], ['Mains détectées', 'Hands detected', 'تم اكتشاف اليدين'], ['Analyse…', 'Analyzing…', 'جارٍ التحليل…'],
    ['Connexion au serveur de reconnaissance perdue : redémarrez la caméra.', 'Connection to the recognition server lost: restart the camera.', 'انقطع الاتصال بخادم التعرف: أعد تشغيل الكاميرا.'],
    ['Service indisponible', 'Service unavailable', 'الخدمة غير متاحة'], ['Erreur', 'Error', 'خطأ'],
    ['Non reconnu', 'Not recognized', 'غير معروفة'], ['Reconnu', 'Recognized', 'معروفة'], ['Incertain', 'Uncertain', 'غير مؤكدة'], ['Corrigé', 'Corrected', 'تم التصحيح'], ['Épelé', 'Spelled', 'تمت التهجئة'],
    ['Choisir ce signe', 'Choose this sign', 'اختيار هذه الإشارة'], ['Retenir cette lecture', 'Keep this reading', 'اعتماد هذه القراءة'],
    ['Probabilités relatives entre les lectures du décodeur (sans dictionnaire).', 'Relative probabilities between decoder readings (no dictionary).', 'احتمالات نسبية بين قراءات فك الترميز (بدون قاموس).'],
    ['Claude analyse les candidats du modèle…', 'Claude is analyzing the model candidates…', 'يحلل Claude مرشحي النموذج…'],
    ['Claude adapte la phrase au vocabulaire signable…', 'Claude is adapting the sentence to the signable vocabulary…', 'يكيّف Claude الجملة مع المفردات القابلة للإشارة…'],
    ['Cliquer pour lire cette interprétation', 'Click to read this interpretation', 'انقر لقراءة هذا التفسير'],
    ['Probabilité relative = reconnaissance mesurée par le modèle × plausibilité estimée par Claude, normalisée entre les propositions.', 'Relative probability = recognition measured by the model × plausibility estimated by Claude, normalized across suggestions.', 'الاحتمال النسبي = التعرف المقاس بالنموذج × المعقولية المقدّرة من Claude، مع التطبيع بين الاقتراحات.'],
    ['Dictée non prise en charge par ce navigateur (utiliser Chrome ou Edge).', 'Dictation not supported by this browser (use Chrome or Edge).', 'الإملاء غير مدعوم في هذا المتصفح (استعمل Chrome أو Edge).'],
    ["Génération de l'animation…", 'Generating animation…', 'جارٍ إنشاء الحركة…'],
    ['Mot', 'Word', 'الكلمة'], ['Signe', 'Sign', 'الإشارة'], ['Statut', 'Status', 'الحالة'], ['Source', 'Source', 'المصدر'], ['Rendu ASL', 'ASL rendering', 'الأداء بالإشارة'], ['Correspondance', 'Match', 'التطابق'], ['Confiance', 'Confidence', 'الثقة'],
    ['Cliquer pour revoir', 'Click to watch again', 'انقر للمشاهدة مجددًا'], ["Pas d'animation de référence", 'No reference animation', 'لا توجد حركة مرجعية'], ['Mot hors vocabulaire : à épeler', 'Out-of-vocabulary word: fingerspell it', 'كلمة خارج المفردات: تُهجّى'],
    ['Aucun signe', 'No sign', 'لا توجد إشارة'], ['Aucune animation disponible', 'No animation available', 'لا توجد حركة متاحة'],
    ["Mots à épeler (tirets) : l'avatar ne les signe pas encore, les épeler ou les écrire.", 'Words to fingerspell (dashes): the avatar does not sign them yet; fingerspell or write them.', 'كلمات للتهجئة (بالشرطات): لا تؤديها الشخصية بعد؛ تهجَّها أو اكتبها.'],
    ['IX-me / IX-you = pointer vers soi / vers le patient.', 'IX-me / IX-you = point to yourself / to the patient.', 'IX-me / IX-you = الإشارة إلى نفسك / إلى المريض.'],
    ['Nombres, doses ou dates : à montrer par écrit.', 'Numbers, doses or dates: show them in writing.', 'الأرقام أو الجرعات أو التواريخ: تُعرض كتابةً.'],
    ['Pronoms I/ME/YOU = signes de pointage non couverts par les données : montrer du doigt.', 'Pronouns I/ME/YOU = pointing signs not covered by the data: point with your finger.', 'الضمائر I/ME/YOU = إشارات بالإصبع غير موجودة في البيانات: أشر بإصبعك.'],
    ['Supprimer définitivement cette traduction ?', 'Permanently delete this translation?', 'حذف هذه الترجمة نهائيًا؟'],
    ['Terminer cette consultation et passer à un autre patient ?', 'End this consultation and move to another patient?', 'إنهاء هذه الاستشارة والانتقال إلى مريض آخر؟'],
    ['Supprimer définitivement toutes les traductions de cette session ?', 'Permanently delete all translations in this session?', 'حذف كل ترجمات هذه الجلسة نهائيًا؟'],
    ["Supprimer définitivement l'historique de toutes vos consultations ? Les dossiers patients sont conservés.", 'Permanently delete the history of all your consultations? Patient records are kept.', 'حذف سجل كل استشاراتك نهائيًا؟ تُحفظ ملفات المرضى.'],
    ['Se déconnecter ? La consultation reste enregistrée.', 'Sign out? The consultation stays saved.', 'تسجيل الخروج؟ تبقى الاستشارة محفوظة.'],
    ['Conservation : jusqu\'à suppression manuelle (réglable dans Paramètres → Confidentialité).', 'Retention: until deleted manually (set in Settings → Privacy).', 'الاحتفاظ: إلى غاية الحذف اليدوي (يُضبط في الإعدادات ← الخصوصية).'],
    ['Aucun patient.', 'No patient.', 'لا يوجد مريض.'], ['Aucun patient ne correspond.', 'No matching patient.', 'لا يوجد مريض مطابق.'],
    ['Aucun patient enregistré : choisissez « Nouveau patient ».', 'No patient saved: choose “New patient”.', 'لا يوجد مريض مسجّل: اختر «مريض جديد».'],
    ['Choisissez un patient dans la liste ou créez-en un.', 'Choose a patient from the list or create one.', 'اختر مريضًا من القائمة أو أنشئ ملفًا جديدًا.'],
    ['Motif de consultation obligatoire.', 'Reason for consultation is required.', 'سبب الاستشارة إلزامي.'],
    ['Les deux mots de passe diffèrent.', 'The two passwords differ.', 'كلمتا المرور غير متطابقتين.'],
    ['Motif :', 'Reason:', 'السبب:'],
    ['Caméra', 'Camera', 'الكاميرا'], ['Dictée vocale', 'Voice dictation', 'الإملاء الصوتي'], ['Épellation', 'Fingerspelling', 'التهجئة'], ['Avatar 3D', '3D avatar', 'الشخصية ثلاثية الأبعاد'], ['Serveur IA', 'AI server', 'خادم الذكاء الاصطناعي'],
    ['aucune caméra détectée', 'no camera detected', 'لم يتم اكتشاف أي كاميرا'], ['aucun micro détecté', 'no microphone detected', 'لم يتم اكتشاف أي ميكروفون'],
    ['non prise en charge par ce navigateur (Chrome ou Edge)', 'not supported by this browser (Chrome or Edge)', 'غير مدعوم في هذا المتصفح (Chrome أو Edge)'],
    ['disponible (en-US)', 'available (en-US)', 'متاح (en-US)'], ['non prise en charge', 'not supported', 'غير مدعوم'], ['en chargement ou injoignable', 'loading or unreachable', 'قيد التحميل أو غير متاح'],
    ['modèle absent', 'model missing', 'النموذج غير موجود'], ['modèle CTC chargé', 'CTC model loaded', 'نموذج CTC محمَّل'],
    ['disponible, désactivée', 'available, disabled', 'متاح، غير مفعّل'], ['inactive (pas de clé API) · traduction par règles', 'inactive (no API key) · rule-based translation', 'غير مفعّل (لا يوجد مفتاح API) · ترجمة بالقواعد'],
    ['Phrase préconfigurée choisie par le patient, lue à voix haute', 'Preset sentence chosen by the patient, read aloud', 'جملة جاهزة اختارها المريض، قُرئت بصوت عالٍ'],
    ['Symptômes', 'Symptoms', 'الأعراض'], ['Parties du corps', 'Body parts', 'أعضاء الجسم'], ['Personnel médical', 'Medical staff', 'الطاقم الطبي'], ['Établissements', 'Facilities', 'المؤسسات الصحية'], ['Traitements', 'Medication', 'العلاجات'], ['Urgence', 'Emergency', 'الطوارئ'], ['Consultation', 'Consultation', 'الاستشارة'],
    ['Symptoms', 'Symptoms', 'الأعراض'], ['Body Parts', 'Body Parts', 'أعضاء الجسم'], ['Medical Staff', 'Medical Staff', 'الطاقم الطبي'], ['Medical Facilities', 'Medical Facilities', 'المؤسسات الصحية'], ['Medication', 'Medication', 'العلاجات'], ['Emergency', 'Emergency', 'الطوارئ'],
    ['Reconnu par la caméra uniquement', 'Recognized by the camera only', 'تتعرف عليها الكاميرا فقط'],
    ["Pas de signe dans les données : épeler (fingerspelling) ou reformuler avec l'IA", 'No sign in the data: fingerspell or rephrase with the AI', 'لا توجد إشارة في البيانات: تُهجّى أو تُعاد صياغتها بالذكاء الاصطناعي'],
    ['Reconnu par la caméra et animé : cliquer pour voir l\'avatar', 'Recognized by the camera and animated: click to watch the avatar', 'معروفة ومتحركة: انقر لمشاهدة الشخصية'],
    ['Animé (non reconnu par la caméra) : cliquer pour voir l\'avatar', 'Animated (not recognized by the camera): click to watch the avatar', 'متحركة (لا تتعرف عليها الكاميرا): انقر لمشاهدة الشخصية'],
    // messages du serveur
    ['Identifiant ou mot de passe incorrect', 'Wrong username or password', 'اسم المستخدم أو كلمة المرور غير صحيحة'],
    ['Cet identifiant existe déjà', 'This username already exists', 'اسم المستخدم هذا موجود بالفعل'],
    ['Mot de passe : 8 caractères minimum', 'Password: at least 8 characters', 'كلمة المرور: 8 أحرف على الأقل'],
    ['Identifiant : 3 à 40 caractères (lettres, chiffres, . _ -)', 'Username: 3 to 40 characters (letters, digits, . _ -)', 'اسم المستخدم: من 3 إلى 40 حرفًا (حروف، أرقام، . _ -)'],
    ['Nom du médecin obligatoire', "Doctor's name is required", 'اسم الطبيب إلزامي'],
    ['Nom et prénom du patient obligatoires', "Patient's last and first names are required", 'الاسم العائلي والشخصي للمريض إلزاميان'],
    ['Date de naissance obligatoire', 'Date of birth is required', 'تاريخ الازدياد إلزامي'],
    ['Téléphone obligatoire (8 chiffres minimum)', 'Phone is required (at least 8 digits)', 'الهاتف إلزامي (8 أرقام على الأقل)'],
    ['Ce patient existe déjà : sélectionnez-le dans « Patient existant »', 'This patient already exists: select them in “Existing patient”', 'هذا المريض موجود بالفعل: اختره من «مريض مسجَّل»'],
    ['Motif de consultation obligatoire', 'Reason for consultation is required', 'سبب الاستشارة إلزامي'],
    ['signe', 'sign', 'إشارة'], ['ignoré', 'skipped (no sign in ASL)', 'تُتجاهل (لا إشارة لها)'], ['hors_vocabulaire', 'out of vocabulary', 'خارج المفردات'],
    ['nombre', 'number (show in writing)', 'رقم (يُعرض كتابةً)'], ['pointage_non_couvert', 'pointing (not in data)', 'إشارة باليد (غير موجودة في البيانات)'],
    ['synonyme', 'synonym', 'مرادف'], ['épelé', 'fingerspelled', 'مُهجّاة'], ['négation', 'negation', 'نفي'],
    ["Voir l'historique du patient", "View patient history", 'عرض سجل المريض'],
    ['État du système', 'System status', 'حالة النظام'], ['Détails', 'Details', 'التفاصيل'],
    ['Micro', 'Microphone', 'الميكروفون'], ['Modèle', 'Model', 'النموذج'],
    ['Traduction en direct', 'Live Translation', 'الترجمة المباشرة'],
    ['Main non détectée', 'Hand not detected', 'لم يتم اكتشاف اليد'],
  ];
  // Textes générés avec des valeurs : [expression française, anglais, arabe] (remplacements globaux, dans l'ordre)
  const R = [
    [/^Modèle GPU Kaggle · (\w+) · (\d+) signes · F1 test ([\d.]+)$/, 'Kaggle GPU model · $1 · $2 signs · test F1 $3', 'نموذج GPU Kaggle · $1 · $2 إشارة · F1 الاختبار $3'],
    [/^(\d+) signes reconnus par la caméra, (\d+) signes animés par l'avatar \((\d+) au total\), plus l'épellation lettre par lettre$/, '$1 signs recognized by the camera, $2 signs animated by the avatar ($3 in total), plus letter-by-letter fingerspelling', '$1 إشارة تتعرف عليها الكاميرا، و$2 إشارة تؤديها الشخصية ($3 إجمالًا)، إضافة إلى التهجئة حرفًا حرفًا'],
    [/^Confiance : (\d+) %(?: \(sous le seuil de (\d+) %\))?$/, (m, a, b) => `Confidence: ${a} %` + (b ? ` (below the ${b} % threshold)` : ''), (m, a, b) => `الثقة: ${a} %` + (b ? ` (أقل من عتبة ${b} %)` : '')],
    [/^Probabilité relative : (\d+) %$/, 'Relative probability: $1 %', 'الاحتمال النسبي: $1 %'],
    [/^Épelé : (.+)$/, 'Spelled: $1', 'التهجئة: $1'],
    [/^Signe (\d+)\/(\d+) : (.+)$/, 'Sign $1/$2: $3', 'الإشارة $1/$2: $3'],
    [/^(\d+) signes? animés?( · (\d+) sans animation| · prêt)$/, (m, a, b, c) => `${a} sign${a > 1 ? 's' : ''} animated` + (c ? ` · ${c} without animation` : ' · ready'), (m, a, b, c) => `${a} إشارة متحركة` + (c ? ` · ${c} بدون حركة` : ' · جاهزة')],
    [/^(\d+) signes animés$/, '$1 animated signs', '$1 إشارة متحركة'],
    [/^(\d+) signes animés · avatar humain$/, '$1 animated signs · human avatar', '$1 إشارة متحركة · شخصية بشرية'],
    [/^(\w+) · (\d+) signes$/, '$1 · $2 signs', '$1 · $2 إشارة'],
    [/^(\d+) détectée?s? · autorisation (autorisée|à autoriser|refusée|inconnue)$/, (m, n, p) => `${n} detected · permission ${{ autorisée: 'granted', 'à autoriser': 'to be granted', refusée: 'denied', inconnue: 'unknown' }[p]}`, (m, n, p) => `${n} مكتشف · الإذن ${{ autorisée: 'ممنوح', 'à autoriser': 'مطلوب', refusée: 'مرفوض', inconnue: 'غير معروف' }[p]}`],
    [/^(\d+) voix anglaises?$/, '$1 English voice(s)', '$1 صوت إنجليزي'],
    [/^active · (.+)$/, 'active · $1', 'مفعّل · $1'],
    [/^Connecté : (.+)$/, 'Signed in: $1', 'متصل: $1'],
    [/^(\d+) caméras? détectées?\.$/, '$1 camera(s) detected.', '$1 كاميرا مكتشفة.'],
    [/^Micros détectés : (.+)$/, 'Microphones detected: $1', 'الميكروفونات المكتشفة: $1'],
    [/^Caméra inaccessible : (.+)$/, 'Camera unavailable: $1', 'الكاميرا غير متاحة: $1'],
    [/^Erreur micro : (.+)$/, 'Microphone error: $1', 'خطأ في الميكروفون: $1'],
    [/^IA indisponible \((.+)\) : traduction par règles\.$/, 'AI unavailable ($1): rule-based translation.', 'الذكاء الاصطناعي غير متاح ($1): ترجمة بالقواعد.'],
    [/^Sans signe dans les données : (.+)\. À épeler \(tirets\), à montrer ou à écrire ; l'IA Claude peut proposer un équivalent signable\.$/, 'No sign in the data: $1. Fingerspell (dashes), show or write it; Claude AI can suggest a signable equivalent.', 'لا توجد إشارة في البيانات: $1. تُهجّى (بالشرطات) أو يُشار إليها أو تُكتب؛ ويمكن لـ Claude اقتراح بديل قابل للإشارة.'],
    [/^Conservation : les sessions de plus de (\d+) jours? sont supprimées automatiquement\.$/, 'Retention: sessions older than $1 day(s) are deleted automatically.', 'الاحتفاظ: تُحذف تلقائيًا الجلسات التي يتجاوز عمرها $1 يوم.'],
    [/^Patient : (.+)$/, 'Patient: $1', 'المريض: $1'],
    [/^Début : (.+)$/, 'Started: $1', 'البداية: $1'],
    [/^Dernière : (.+)$/, 'Last: $1', 'الأخيرة: $1'],
    [/^Allergies : (.+)$/, 'Allergies: $1', 'الحساسية: $1'],
    [/^⚠ Allergies : (.+)$/, '⚠ Allergies: $1', '⚠ الحساسية: $1'],
    [/^Antécédents : (.+)$/, 'History: $1', 'السوابق: $1'],
    [/^traductions? dans cette consultation\.$/, 'translation(s) in this consultation.', 'ترجمة في هذه الاستشارة.'],
    [/^Glosses ASL : (.+) · traduction par règles$/, 'ASL glosses: $1 · rule-based translation', 'الإشارات المكتوبة: $1 · ترجمة بالقواعد'],
    [/^Glosses retenues : (.+) · probabilité relative (.+)$/, 'Selected glosses: $1 · relative probability $2', 'الإشارات المعتمدة: $1 · الاحتمال النسبي $2'],
    [/^Ce que le patient comprendra :$/, 'What the patient will understand:', 'ما سيفهمه المريض:'],
    [/^Avatar : Microsoft Rocketbox « (.+) » \(licence MIT\) · animé par les landmarks réels du clip affiché \(bras, mains, doigts, tête, expressions ARKit\) ; membre absent de l'enregistrement = pose de repos\.$/, 'Avatar: Microsoft Rocketbox “$1” (MIT license) · driven by the real landmarks of the clip shown (arms, hands, fingers, head, ARKit expressions); a limb missing from the recording = rest pose.', 'الشخصية: Microsoft Rocketbox «$1» (رخصة MIT) · تتحرك بنقاط الجسم الحقيقية للمقطع المعروض (الذراعان، اليدان، الأصابع، الرأس، تعابير ARKit)؛ العضو الغائب عن التسجيل = وضعية راحة.'],
    [/^(.+) · (\d+)\/(\d+) couverts$/, (m, c, a, b) => `${tr(c)} · ${a}/${b} covered`, (m, c, a, b) => `${tr(c)} · ${a}/${b} مغطاة`],
    [/^(\d+) caméras? détectées?\. Les noms apparaissent après autorisation \(Tableau de bord → Vérifier\)\.$/, '$1 camera(s) detected. Names appear after permission (Dashboard → Check).', '$1 كاميرا مكتشفة. تظهر الأسماء بعد الإذن (لوحة القيادة ← فحص).'],
    [/^Modèle convolutions \+ attention \(perte CTC\) entraîné sur le dataset Google ASL Fingerspelling, testé sur des signeurs non vus\. Validation : (.+)\. Score = \(N − D\) \/ N, D = distance de Levenshtein\.$/, 'Convolution + attention model (CTC loss) trained on the Google ASL Fingerspelling dataset, tested on unseen signers. Validation: $1. Score = (N − D) / N, D = Levenshtein distance.', 'نموذج التفافات + انتباه (خسارة CTC) دُرّب على مجموعة بيانات Google ASL Fingerspelling، واختُبر على أشخاص لم يرهم. التحقق: $1. النتيجة = (N − D) / N، حيث D = مسافة ليفنشتاين.'],
    [/^Clé API absente : définir ANTHROPIC_API_KEY ou créer (\S+)\. Sans clé, l'application traduit par règles locales\.$/, 'No API key: set ANTHROPIC_API_KEY or create $1. Without a key, the app translates with local rules.', 'لا يوجد مفتاح API: عرّف ANTHROPIC_API_KEY أو أنشئ $1. بدون مفتاح، يترجم التطبيق بقواعد محلية.'],
    [/^IA Claude indisponible : (.+)\. Traduction par règles locales\.$/, (m, a) => `Claude AI unavailable: ${tr(a + '.').replace(/\.$/, '')}. Rule-based local translation.`, (m, a) => `الذكاء الاصطناعي Claude غير متاح: ${tr(a + '.').replace(/\.$/, '')}. ترجمة بقواعد محلية.`],
    [/^Clé API absente : définir ANTHROPIC_API_KEY ou créer (\S+?)\.?$/, 'No API key: set ANTHROPIC_API_KEY or create $1.', 'لا يوجد مفتاح API: عرّف ANTHROPIC_API_KEY أو أنشئ $1.'],
    [/^Modèle d'épellation : score test (.+)$/, 'Fingerspelling model: test score $1', 'نموذج التهجئة: نتيجة الاختبار $1'],
    [/^Identifiant : (.+)$/, 'Username: $1', 'اسم المستخدم: $1'],
    [/^Signe isolé choisi dans le vocabulaire :$/, 'Isolated sign chosen from the vocabulary:', 'إشارة منفردة مختارة من المفردات:'],
  ];
  // Fragments (lignes composées : âge, dossier, nombre de consultations…) — appliqués si rien d'autre ne correspond
  const F = [
    [/(\d+) ans\b/g, '$1 y/o', '$1 سنة'], [/\bné\(e\) le\b/g, 'born', 'مزداد(ة) في'], [/\bdossier\b/g, 'file', 'ملف'],
    [/(\d+) consultations?\b/g, (m, n) => `${n} consultation${n > 1 ? 's' : ''}`, '$1 استشارة'], [/\bdernière\b/g, 'last', 'آخرها'],
    [/(\d+) traductions?\b/g, (m, n) => `${n} translation${n > 1 ? 's' : ''}`, '$1 ترجمة'], [/● En cours ·/g, '● Current ·', '● جارية ·'],
    [/\bFemme\b/g, 'Female', 'أنثى'], [/\bHomme\b/g, 'Male', 'ذكر'],
    [/reconnaissance \(modèle\)/g, 'recognition (model)', 'التعرف (النموذج)'], [/plausibilité \(Claude\)/g, 'plausibility (Claude)', 'المعقولية (Claude)'],
    [/Texte → ASL/g, 'Text → ASL', 'نص ← إشارة'], [/ASL → texte/g, 'ASL → text', 'إشارة ← نص'],
    [/mains visibles/g, 'hands visible', 'اليدان ظاهرتان'],
  ];
  const IDX = { en: 1, ar: 2 };
  const maps = { en: new Map(), ar: new Map() };
  for (const row of D) for (const l of ['en', 'ar']) maps[l].set(row[0], row[IDX[l]]);

  let lang = localStorage.getItem('asl_lang') || 'fr';
  function tr(src) {
    if (lang === 'fr' || src == null) return src;
    const core = String(src).replace(/\s+/g, ' ').trim();
    if (!core) return src;
    const lead = String(src).match(/^\s*/)[0], trail = String(src).match(/\s*$/)[0];
    const exact = maps[lang].get(core);
    if (exact != null) return lead + exact + trail;
    const frag = (txt) => { let out = txt; for (const f of F) out = out.replace(f[0], f[IDX[lang]]); return out; };
    for (const r of R) if (r[0].test(core)) return lead + frag(core.replace(r[0], r[IDX[lang]])) + trail;
    const out = frag(core);
    return out !== core ? lead + out + trail : src;
  }

  const SKIP = new Set(['SCRIPT', 'STYLE', 'TEXTAREA', 'CODE']);
  const texts = new WeakMap();   // nœud texte -> { src, out }
  const ATTRS = ['placeholder', 'title', 'aria-label'];
  function doText(n) {
    const p = n.parentNode; if (!p || SKIP.has(p.nodeName) || p.closest?.('.notr')) return;
    let rec = texts.get(n);
    if (!rec || n.nodeValue !== rec.out) rec = { src: n.nodeValue };
    rec.out = tr(rec.src); texts.set(n, rec);
    if (n.nodeValue !== rec.out) n.nodeValue = rec.out;
  }
  function doAttrs(el) {
    if (el.closest?.('.notr')) return;
    for (const a of ATTRS) {
      if (!el.hasAttribute(a)) continue;
      const cur = el.getAttribute(a), key = 'i18n' + a.replace('-', '');
      if (el.dataset[key + 'Out'] !== cur) el.dataset[key] = cur;
      const out = tr(el.dataset[key]);
      el.dataset[key + 'Out'] = out;
      if (cur !== out) el.setAttribute(a, out);
    }
  }
  function walk(root) {
    if (root.nodeType === 3) { doText(root); return; }
    if (root.nodeType !== 1 || SKIP.has(root.nodeName)) return;
    doAttrs(root);
    const it = document.createTreeWalker(root, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
    for (let n = it.nextNode(); n; n = it.nextNode()) (n.nodeType === 3 ? doText : doAttrs)(n);
  }
  let busy = false;
  const obs = new MutationObserver((muts) => {
    if (busy) return; busy = true;
    for (const m of muts) {
      if (m.type === 'characterData') doText(m.target);
      else if (m.type === 'attributes') doAttrs(m.target);
      else m.addedNodes.forEach(walk);
    }
    obs.takeRecords(); busy = false;
  });
  function apply() {
    document.documentElement.lang = lang;
    document.documentElement.dir = lang === 'ar' ? 'rtl' : 'ltr';
    busy = true; walk(document.body); obs.takeRecords(); busy = false;
    document.querySelectorAll('.langSel').forEach((s) => { s.value = lang; });
    document.querySelectorAll('.langBtn').forEach((b) => { const on = b.dataset.lang === lang; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); });
  }
  const nativeConfirm = window.confirm.bind(window);
  window.confirm = (msg) => nativeConfirm(tr(msg));
  window.i18n = { tr, get lang() { return lang; },
    set(l) { lang = ['fr', 'en', 'ar'].includes(l) ? l : 'fr'; localStorage.setItem('asl_lang', lang); apply(); } };
  document.addEventListener('DOMContentLoaded', () => {
    apply();
    obs.observe(document.body, { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ATTRS });
    document.querySelectorAll('.langSel').forEach((s) => s.addEventListener('change', () => window.i18n.set(s.value)));
    document.querySelectorAll('.langBtn').forEach((b) => b.addEventListener('click', () => window.i18n.set(b.dataset.lang)));
  });
})();
