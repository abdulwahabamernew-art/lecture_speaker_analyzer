## Design Concept
يتبنى هذا العرض طابعاً أكاديمياً بحثياً (Research/Academic) موجهاً للمناقشات العلمية والمؤتمرات، مستلهماً من معايير المجلات العلمية الرصينة (مثل Nature) مقترنة بالدقة الهندسية لخطوط IBM. تم تجنب الكليشيهات البصرية الشائعة للذكاء الاصطناعي (كالأدمغة المتوهجة أو النيون)، واستبدالها بنهج بصري يعتمد على الموجات الصوتية التجريدية الهادئة والبيئات التعليمية الواقعية. تعتمد لوحة الألوان على التباين الرصين: خلفية رمادية فاتحة جداً، مع لون أساسي كحلي (Navy) يعكس الموثوقية، ولون أحمر (Red) يُستخدم حصرياً لإبراز النتائج والمقاييس العلمية. تم استخدام اللون الأبيض النقي (#FFFFFF) للأسطح لضمان أعلى درجات التباين والوضوح للمخططات العلمية والمعادلات. يعتمد التنسيق الطباعي على مجموعة "Engineered serif" بصوتها الدقيق والمؤسسي.

## Visual Language
*   **الصور (Imagery):** التركيز على البيئات الأكاديمية (قاعات المحاضرات، معدات الصوت، المخططات الطيفية) والموجات الصوتية التجريدية الهادئة. يُمنع تماماً استخدام الصور التقنية العامة أو الأدمغة المتوهجة. يجب أن تعكس الصور الجانب العلمي والتعليمي بواقعية وإضاءة طبيعية.
*   **الحاويات (Containers):** تصميم يعتمد على البطاقات ذات الزوايا الحادة (0px radius) لتعزيز الصرامة الأكاديمية. لا توجد ظلال (Drop shadows). يتم تمييز البطاقات بشريط علوي رفيع (Accent bar) باللون الأساسي. حواف الصور المؤطرة تكون بدون خطوط محيطة (No stroke).
*   **الأيقونات (Icons):** أيقونات خطية (Outline) دقيقة، تُستخدم باعتدال في قوائم التحديات أو الخطوات المنهجية فقط.
*   **تصوير البيانات (Dataviz):** جداول علمية بخطوط أفقية فقط (بدون خطوط عمودية). المخططات البيانية تستخدم اللون الأساسي (الكحلي) للسلسلة الرئيسية، واللون الأحمر (Accent) حصرياً لتسليط الضوء على النتائج البارزة (مثل انخفاض WER).
*   **العنصر المتكرر (Motif):** خط أفقي رفيع باللون الكحلي أسفل عناوين الشرائح، مع ترقيم أكاديمي دقيق (مثل 1.1، 1.2) في الزاوية السفلية اليسرى.

## Layout Directives
*   **Global:** هوامش 60px. محاذاة النصوص لليمين (RTL). تخصيص مساحة سفلية للمراجع (Citations) بحجم خط صغير.
*   **Special pages:**
    *   الغلاف (Cover): عنوان رئيسي، عنوان فرعي، وبيانات الباحث فقط.
    *   الفواصل (Section dividers): رقم القسم وعنوانه بخط كبير مع خط أفقي فاصل.
    *   الخاتمة (Closing): تكرار لتصميم الغلاف مع دعوة للأسئلة.
*   **Slide map:**

| id | pattern | image layout | cutouts | density |
|---|---|---|---|---|
| cover | عنوان مع خلفية صوتية تجريدية | cover-full-bleed-center(خلفية تجريدية هادئة للموجات الصوتية) | none | low |
| challenges | شبكة من 4 بطاقات للتحديات | cards-4(سيناريوهات محاضرات: قاعة، مختبر، مجموعة دراسة، منصة) | none | medium |
| architecture | مخطط هيكلي للمعمارية | none | none | high |
| data_strategy | نص مع صورة جانبية | side@left(استوديو تسجيل أو معدات خلط صوت أكاديمية) | none | medium |
| phase1_diarization | نص مع صورة داخلية | inset-narrow@right(مخطط طيفي للصوت على شاشة) | none | medium |
| phase1_results | جدول النتائج العلمية | none | none | high |
| phase2_asr_align | نص مع صورة جانبية | side@right(واجهة برمجية لربط النص بالصوت) | none | medium |
| phase2_results | رسم بياني للنتائج | none | none | high |
| phase3_roles | مخطط دائري للأدوار | none | none | medium |
| phase4_pipeline_output | نص مع صورة داخلية | inset@left(تقرير تحليلي مطبوع أو معروض على شاشة) | none | medium |
| future_roadmap | شريط سفلي للرؤية المستقبلية | band-bottom(قاعة محاضرات جامعية كبيرة وفارغة) | none | low |

## Design Tokens
| token | hex | usage |
|---|---|---|
| primary | #1C355E | العناوين الرئيسية، الأشرطة العلوية للبطاقات، السلسلة الرئيسية في المخططات |
| body-text | #1A1F24 | النصوص الأساسية، الجداول، المحاور |
| secondary-text | #4A5568 | المراجع، الملاحظات السفلية، النصوص الثانوية |
| background | #F4F7F6 | خلفية الشرائح (رمادي بارد وهادئ) |
| surface | #FFFFFF | خلفية البطاقات والمخططات (يُسمح بالأبيض النقي لضمان دقة المخططات العلمية) |
| accent | #D32F2F | إبراز النتائج الهامة (WER)، الأرقام الرئيسية، وسلسلة البيانات المميزة فقط |

| role | family | size (px) | weight | color | applies_to |
|---|---|---|---|---|---|
| display | IBM Plex Sans Arabic | 56-64 | 700 | primary | عناوين الغلاف والفواصل |
| heading | IBM Plex Sans Arabic | 36-44 | 700 | primary | عناوين الشرائح |
| body | Noto Naskh Arabic | 22-28 | 400 | body-text | النصوص الأساسية والقوائم |
| data | IBM Plex Sans Arabic | 20-24 | 400 | body-text | الأرقام، الجداول، تسميات المخططات |
| caption | Noto Naskh Arabic | 14-18 | 400 | secondary-text | المراجع، أرقام الصفحات، المصادر |
| code | JetBrains Mono | 18-20 | 400 | secondary-text | الأوامر البرمجية (CLI) |

## Guardrails
*   يُمنع استخدام التدرجات اللونية (Gradients) أو الظلال (Shadows) في أي عنصر رسومي أو نصي.
*   يُمنع استخدام الصور التقنية المبتذلة (الكود الأخضر المتساقط، الأدمغة الرقمية، الروبوتات).
*   يُمنع استخدام اللون الأحمر (Accent) لأغراض تزيينية؛ يُستخدم حصرياً للبيانات والنتائج.
*   يجب الحفاظ على الحد الأدنى لحجم الخط (14px) للمراجع لضمان المقروئية الأكاديمية.

## Color contrast
Checked by the slides add-on against the Colors table (WCAG contrast: text under 24 px — under 19 px at font-weight 700+ — needs 4.5:1; larger text and meaningful graphics need 3:1).
Text under 24 px uses only colors whose row says "any text" or the listed smaller-text variant (the -text rows added to the Colors table); card titles, subheads and labels under 24 px count as smaller text unless their font-weight is 700+. Keep the original accent hex for fills, lines, charts and large numerals. Text on a card, tag or icon tile filled with one of these colors uses the token its row gives "as a fill" — never another accent.

| token | hex | lowest contrast on the deck's backgrounds | text use |
|---|---|---|---|
| primary | #1C355E | 11.32:1 on background | any text; as a fill, text on it: surface (12.20:1) |
| body-text | #1A1F24 | 15.39:1 on background | any text |
| secondary-text | #4A5568 | 6.98:1 on background | any text |
| accent | #D32F2F | 4.61:1 on background | any text; as a fill, text on it: surface (4.97:1) |

## Image frames
Before writing a page with frames, follow visuals/generation.md relative to the Slides SKILL.md and obtain its assets. Use the listed coordinates (px, x and y from the top left) only on the 1280×720 reference canvas. On any other canvas, reflow all frames, text boxes and panels within the actual page bounds, keeping each listed aspect_ratio. Generate one image per frame with exactly the listed aspect_ratio and place each image in its own frame (cover-fit); never reuse one image for several frames. Text boxes are where the layout expects the page text; when a layout lists no title box, the page title goes at the top of its first text box, in the same column — page titles and source notes never run across an image frame. Overlay rows put text on the image: ask the image prompt to keep that text box calm and the subject elsewhere, then look at the generated image before writing the page and move the text block only where the final crop fits the whole group and padding. Check the backing through the last wrapped line. On an overlay cover, keep that block vertically balanced wherever it goes — about equal room above and below it on its side (the full canvas height, or the calm band it moved into) and at least 60 px from the top and bottom edges. A scrim, fade or panel under that text takes its color from the area it covers — on a dark area the palette color closest to that area's hue (or the darkest text color) at about 0.7 opacity with white text, on a light area the page background color at about 0.8 with the darkest text color — never a color the image does not have.
Rows marked (n items) list one line per item count: pick the line for the number of items the page actually has. Keep one frame per item on the actual page and generate each image with that line's aspect_ratio. If the page's count is not listed, use another image layout from the catalog that lists that count — never drop the images or leave a gap.
A text box given as w×h is available space beside the image, not a fill target. Estimate at the Text role sizes; keep each heading with its lines and each note with its group, about one line apart. Center the stack in the usable box unless intentional whitespace is specified. Leave spare space around it: do not add filler, force sizes up or pin a note to the bottom.

| id | layout | image frame(s): x, y, w×h → aspect_ratio | text box(es): x, y, w×h or width (lines) |
|---|---|---|---|
| cover | cover-full-bleed-center (overlay) | 0, 0, 1280×720 → 16:9 | 140, 108, 1000 wide — title (at most 2 lines, never one word on a line), one subtitle line, one meta line |
| challenges (3 items) | cards-4 | 60, 217, 360×270 → 4:3; 460, 217, 360×270 → 4:3; 860, 217, 360×270 → 4:3 | 60, 60, 900 wide (title); 60, 517, 360 wide (2 lines); 460, 517, 360 wide (2 lines); 860, 517, 360 wide (2 lines) |
| challenges (4 items) | cards-4 | 60, 222, 260×260 → 1:1; 360, 222, 260×260 → 1:1; 660, 222, 260×260 → 1:1; 960, 222, 260×260 → 1:1 | 60, 60, 900 wide (title); 60, 512, 260 wide (2 lines); 360, 512, 260 wide (2 lines); 660, 512, 260 wide (2 lines); 960, 512, 260 wide (2 lines) |
| challenges (5 items) | cards-4 | 60, 219, 213×266 → 4:5; 297, 219, 213×266 → 4:5; 534, 219, 213×266 → 4:5; 770, 219, 213×266 → 4:5; 1007, 219, 213×266 → 4:5 | 60, 60, 900 wide (title); 60, 515, 213 wide (2 lines); 297, 515, 213 wide (2 lines); 534, 515, 213 wide (2 lines); 770, 515, 213 wide (2 lines); 1007, 515, 213 wide (2 lines) |
| challenges (6 items) | cards-4 | 60, 222, 173×260 → 2:3; 257, 222, 173×260 → 2:3; 455, 222, 173×260 → 2:3; 652, 222, 173×260 → 2:3; 849, 222, 173×260 → 2:3; 1047, 222, 173×260 → 2:3 | 60, 60, 900 wide (title); 60, 512, 173 wide (2 lines); 257, 512, 173 wide (2 lines); 455, 512, 173 wide (2 lines); 652, 512, 173 wide (2 lines); 849, 512, 173 wide (2 lines); 1047, 512, 173 wide (2 lines) |
| data_strategy | side@left | 0, 0, 480×720 → 2:3 | 540, 120, 680×544 |
| phase1_diarization | inset-narrow@right | 880, 150, 340×510 → 2:3 | 60, 60, 1160 wide (title); 60, 150, 780×510 |
| phase2_asr_align | side@right | 800, 0, 480×720 → 2:3 | 60, 120, 680×544 |
| phase4_pipeline_output | inset@left | 60, 65, 472×590 → 4:5 | 620, 120, 600×535 |
| future_roadmap | band-bottom | 0, 272, 1280×448 → 21:9 | 60, 40, 1160 wide (2 lines) |
