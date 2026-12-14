import ArticleContents from "../components/ArticleContents.jsx";
import { EditorialPanel, EditorialMetric, EditorialFigure, EditorialNote, Badge } from "@dmitrymake/rk-ui";
import Sources from "../components/Sources.jsx";
import { fmtScore, fmtP, fmtPct, fmtInt } from "../format.js";
import { AGEEV } from "../segdata.js";

const AUTHOR_RU = {
  nabokov: "В. Набоков",
  gazdanov: "Г. Газданов",
  dostoevsky: "Ф. Достоевский",
  bunin: "И. Бунин",
  kuprin: "А. Куприн",
  aldanov: "М. Алданов",
  osorgin: "М. Осоргин",
  zamyatin: "Е. Замятин",
};
const nm = (id) => AUTHOR_RU[id] || id;
const sha = (s) => `${s.slice(0, 10)}…${s.slice(-6)}`;

export default function Ageev() {
  const lobo = AGEEV.lobo;
  const conf = AGEEV.conformal;
  const lm = AGEEV.lm2500;
  const clrRow = lm.engines.find((e) => e.id === "E3_clr_whiten");
  const letRow = lm.engines.find((e) => e.id === "E3_clr_pure_letters");
  const e5Row = lm.engines.find((e) => e.id === "E5_classic_concat");
  const n2Row = lm.engines.find((e) => e.id === "N2_diag");
  const otch = conf.positive_controls.find((r) => r.id === "nabokov_otchayanie_1934");
  const coc = conf.targets.find((r) => r.id === "cocaine_full");

  return (
    <section className="section" id="ageev">
      <div className="wrap flow">
        <div className="section-head reveal">
          <p className="eyebrow">Эмигрантская проза · 1934</p>
          <h1>«Роман с кокаином»: Марк Леви или Набоков?</h1>
          <p className="prose lead muted">
            В 1934 году в парижском журнале «Числа» вышел «Роман с кокаином» под подписью «М. Агеев».
            В 1985 году Н. Струве выдвинул громкую гипотезу, что за псевдонимом скрывался Владимир Набоков,
            а в 1994 году архивисты установили реального автора — Марка Лазаревича Леви (1898–1973),
            опубликовавшего в том же 1934 году рассказ «Паршивый народ». Проверяем обе версии без опоры на биографию.
          </p>
        </div>

        <ArticleContents
          chapter="ageev"
          items={[
            ["ageev-section-1", "Почему проверяем в два шага"],
            ["ageev-section-2", "Открытый тест 8 авторов: «Отчаяние» проходит, роман — нет"],
            ["ageev-section-3", "18 равнодлинных блоков против «Паршивого народа»"],
            ["ageev-section-4", "Проверка по всем 4 частям и контроль типографики"],
            ["ageev-section-5", "Границы вывода и честные оговорки"],
          ]}
        />

        {/* ── ШАГ 1: ПОСТАНОВКА И ЧИСТОТА КОРПУСА ── */}
        <div className="module reveal">
          <p className="eyebrow" style={{ color: "var(--icon-blue)" }}>01 / Корпус и контроль утечек</p>
          <h2 id="ageev-section-1" style={{ marginTop: 0 }}>Почему проверяем в два шага</h2>
          <p className="prose muted">
            Закрытый список кандидатов легко ошибается, если настоящего автора в нём нет: текст
            неизбежно притянется к ближайшему стилистическому соседу той же эпохи. Поэтому проверка
            разделена на два независимых этапа. Сначала строим очищенную панель из 8 авторов
            ({fmtInt(AGEEV.nPanelWorks)} произведений с уникальными SHA-256: только оригинальная
            русская проза В. Набокова без переводов с английского и пьес, Г. Газданов, И. Бунин,
            А. Куприн, М. Алданов, М. Осоргин, Е. Замятин и Ф. Достоевский) с{" "}
            <strong style={{ color: "var(--text)" }}>конформным open-set гейтом</strong>, калиброванным
            на {fmtInt(AGEEV.openSet.cal_authors.length)} других авторах ({fmtInt(AGEEV.openSet.n_cal_works)} работ).
            Затем напрямую сравниваем «Роман с кокаином» ({fmtInt(AGEEV.cocaineWords)} слов) с рассказом
            Марка Леви «Паршивый народ» ({fmtInt(AGEEV.parshivyWords)} слов, 1934) на равных блоках по{" "}
            {fmtInt(lm.block_words)} слов. Пересечений по 8-граммам между целями и эталонами —{" "}
            {fmtInt(AGEEV.antiLeakHits)}.
          </p>
        </div>

        <div className="grid cols-2 reveal">
          <EditorialMetric
            label="Различимость 8-авторской панели (LOBO)"
            value={fmtScore(lobo.E5_classic_ens.macro_recall, 3)}
            accent="var(--gold)"
            hint={`[ENT]-маска · FW ${fmtScore(lobo.E1_fw_only.macro_recall, 3)} · CLR ${fmtScore(lobo.E3_clr_whiten.macro_recall, 3)} · p = ${fmtP(lobo.E5_classic_ens.perm_p)}`}
          />
          <EditorialMetric
            label="Отложенный open-set FPR (α = 0.05)"
            value={`${fmtInt(conf.neg_holdout_fpr_a005.fp)}/${fmtInt(conf.neg_holdout_fpr_a005.total)}`}
            accent="var(--success)"
            hint={`${fmtInt(AGEEV.openSet.neg_holdout_authors.length)} полностью невидимых авторов вне калибровки и панели`}
          />
          <EditorialMetric
            label="«Роман с кокаином» ↔ «Паршивый народ» (E5)"
            value={`${e5Row.wins_vs_nabokov} блоков`}
            accent="var(--icon-blue)"
            hint={`ближе к Леви, чем к Набокову · p = ${fmtP(e5Row.perm_p)} · ${fmtPct(e5Row.pct_diff, 1)} перц. чужих пар`}
          />
          <EditorialMetric
            label="Контроль чистых букв без пунктуации (CLR)"
            value={`${letRow.wins_vs_nabokov} блоков`}
            accent="var(--gold)"
            hint={`${fmtPct(letRow.pct_diff, 1)} перц. чужих пар · p = ${fmtP(letRow.perm_p)} · типографика снята`}
          />
        </div>

        {/* ── ШАГ 2: ОТКРЫТЫЙ КОНФОРМНЫЙ ТЕСТ ── */}
        <div className="module reveal flow">
          <p className="eyebrow" style={{ color: "var(--icon-blue)" }}>02 / Проверка гипотезы Набокова</p>
          <h2 id="ageev-section-2" style={{ marginTop: 0 }}>«Отчаяние» (1934) проходит порог, «Роман с кокаином» — отклонён</h2>
          <p className="prose muted">
            Перед проверкой спорного романа через ту же модель прогоняем 7 отложенных произведений
            трёх ключевых авторов панели, включая ровесник «Романа с кокаином» — роман В. Набокова
            «Отчаяние» (написан в том же 1934 году). Все 5 отложенных романов (Набоков, два романа
            Газданова и два романа Достоевского) уверенно проходят строгий конформный порог
            α = 0.05 (p = {fmtP(otch.p_conformal)}). «Роман с кокаином» целиком (p = {fmtP(coc.p_conformal)}),
            каждая из его четырёх частей и рассказ «Паршивый народ» отклоняются как «чужая рука».
          </p>

          <EditorialFigure
            label="Таблица 1"
            caption="Открытый конформный тест (ансамбль E5 с симметричной S-нормировкой и [ENT]-маской, порог α = 0.05; отложенный FPR на 15 чужих текстах равен 0/15)."
          >
            <div className="table-scroll" tabIndex={0} role="region" aria-label="Конформный тест 8-авторской панели">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Произведение</th>
                    <th scope="col">Ближайший</th>
                    <th scope="col">S-norm</th>
                    <th scope="col">p (conformal)</th>
                    <th scope="col">Решение (α = 0.05)</th>
                  </tr>
                </thead>
                <tbody>
                  {conf.positive_controls.map((row) => (
                    <tr key={row.id}>
                      <th scope="row">{row.label}</th>
                      <td>{nm(row.top1)}</td>
                      <td className="mono">{row.snorm >= 0 ? "+" : ""}{fmtScore(row.snorm, 2)}</td>
                      <td className="mono">{fmtP(row.p_conformal)}</td>
                      <td>
                        <Badge tone={row.accept_a005 ? "success" : "warning"}>
                          {row.accept_a005 ? `принят (${nm(row.top1)})` : "воздержание (короткий рассказ)"}
                        </Badge>
                      </td>
                    </tr>
                  ))}
                  {conf.targets.map((row) => (
                    <tr key={row.id}>
                      <th scope="row"><strong>{row.label}</strong></th>
                      <td>{nm(row.top1)}</td>
                      <td className="mono">{row.snorm >= 0 ? "+" : ""}{fmtScore(row.snorm, 2)}</td>
                      <td className="mono">{fmtP(row.p_conformal)}</td>
                      <td>
                        <Badge tone="warning">отклонён (чужая рука)</Badge>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </EditorialFigure>
        </div>

        <hr className="rule reveal" />

        {/* ── ШАГ 3: РАВНОДЛИННАЯ ПРЯМАЯ ВЕРИФИКАЦИЯ ── */}
        <div className="module reveal flow">
          <p className="eyebrow" style={{ color: "var(--icon-blue)" }}>03 / Прямая верификация с Марком Леви</p>
          <h2 id="ageev-section-3" style={{ marginTop: 0 }}>18 равнодлинных блоков против «Паршивого народа» (1934)</h2>
          <p className="prose muted">
            Чтобы исключить асимметрию длины между романом ({fmtInt(AGEEV.cocaineWords)} слов) и
            единственным известным рассказом Марка Леви «Паршивый народ» ({fmtInt(AGEEV.parshivyWords)} слов),
            «Роман с кокаином» разбит на {fmtInt(lm.n_cocaine_blocks)} неперекрывающихся блоков по{" "}
            {fmtInt(lm.block_words)} слов. Каждый блок сравнивается с «Паршивым народом» и с
            равнодлинными блоками Набокова, Газданова и Достоевского. Во всех семи независимых
            пространствах признаков (классических и нейросетевых) блоки романа статистически значимо
            ближе к «Паршивому народу», чем к прозе Набокова (доверительные интервалы разницы строго выше нуля).
          </p>

          <EditorialFigure
            label="Таблица 2"
            caption="Среднее косинусное сходство 18 неперекрывающихся блоков «Романа с кокаином» (по 2 500 слов) с «Паршивым народом» против Набокова и Газданова; парный перестановочный p-value и перцентиль в распределении чужих пар той же длины."
          >
            <div className="table-scroll" tabIndex={0} role="region" aria-label="Сравнение 18 блоков по 2500 слов">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Движок</th>
                    <th scope="col">↔ Паршивый народ</th>
                    <th scope="col">↔ Набоков</th>
                    <th scope="col">↔ Газданов</th>
                    <th scope="col">Побед над Набоковым</th>
                    <th scope="col">p (парн.)</th>
                    <th scope="col">Перц. чужих</th>
                  </tr>
                </thead>
                <tbody>
                  {lm.engines.map((row) => (
                    <tr key={row.id}>
                      <th scope="row">{row.label}</th>
                      <td className="mono"><strong>{fmtScore(row.to_parshivy, 4)}</strong></td>
                      <td className="mono">{fmtScore(row.to_nabokov, 4)}</td>
                      <td className="mono">{fmtScore(row.to_gazdanov, 4)}</td>
                      <td className="mono">{row.wins_vs_nabokov}</td>
                      <td className="mono">{fmtP(row.perm_p)}</td>
                      <td className="mono">{fmtPct(row.pct_diff, 1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </EditorialFigure>
        </div>

        {/* ── ШАГ 4: ПО ЧАСТЯМ И ЧИСТЫЕ БУКВЫ ── */}
        <div className="module reveal flow">
          <p className="eyebrow" style={{ color: "var(--icon-blue)" }}>04 / Однородность и контроль издания</p>
          <h2 id="ageev-section-4" style={{ marginTop: 0 }}>Все 4 части романа и удаление всей пунктуации</h2>
          <p className="prose muted">
            По отдельности каждая из четырёх композиционных частей «Романа с кокаином» («Гимназия»,
            «Соня», «Кокаин» и философская часть «Мысли») в пространстве CLR ближе к «Паршивому народу»,
            чем к Набокову, Газданову и Достоевскому. При полном удалении знаков препинания, тире и
            кавычек (контроль чистых букв) результат CLR на 18 блоках не сдвигается ни на сотую долю:
            {" "}{fmtScore(letRow.to_parshivy, 4)} против {fmtScore(letRow.to_nabokov, 4)} ({fmtPct(letRow.pct_diff, 1)} перцентиль, p = {fmtP(letRow.perm_p)}).
          </p>

          <EditorialFigure
            label="Таблица 3"
            caption="Сходство каждой из 4 частей «Романа с кокаином» с «Паршивым народом» и авторами панели в пространстве CLR + Ledoit-Wolf ([ENT]-маска)."
          >
            <div className="table-scroll" tabIndex={0} role="region" aria-label="Сходство по четырём частям романа">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Часть романа</th>
                    <th scope="col">Слов</th>
                    <th scope="col">↔ Паршивый народ</th>
                    <th scope="col">↔ Набоков</th>
                    <th scope="col">↔ Газданов</th>
                    <th scope="col">↔ Достоевский</th>
                  </tr>
                </thead>
                <tbody>
                  {AGEEV.byPartClr.map((part) => (
                    <tr key={part.id}>
                      <th scope="row">{part.label}</th>
                      <td className="mono">{fmtInt(part.words)}</td>
                      <td className="mono"><strong>{fmtScore(part.to_parshivy, 4)}</strong></td>
                      <td className="mono">{fmtScore(part.to_nabokov, 4)}</td>
                      <td className="mono">{fmtScore(part.to_gazdanov, 4)}</td>
                      <td className="mono">{fmtScore(part.to_dostoevsky, 4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </EditorialFigure>

          <p className="prose">
            Внутренняя однородность между четырьмя частями романа стабильна (символьные n-граммы{" "}
            {fmtScore(AGEEV.homogeneity.E4b_char_cos, 3)}, ансамбль E5 {fmtScore(AGEEV.homogeneity.E5_classic_concat, 3)},
            служебные слова {fmtScore(AGEEV.homogeneity.E1_fw_only, 3)}); философский сдвиг в части
            «Мысли» не указывает на вторую руку. При этом на CLR ({fmtScore(clrRow.to_parshivy, 4)},
            {fmtPct(clrRow.pct_diff, 1)} перцентиль) и диагностическом контрастивном энкодере N2
            ({n2Row.wins_vs_nabokov} против Набокова и {n2Row.wins_vs_gazdanov} против Газданова)
            сцепка с «Паршивым народом» остаётся устойчивой на всём протяжении романа.
          </p>
        </div>

        {/* ── ШАГ 5: ЧЕСТНЫЕ ОГОВОРКИ ── */}
        <div className="module reveal">
          <h2 id="ageev-section-5">Границы вывода и честные оговорки</h2>
          <EditorialNote title="Единое электронное издание 1990 года и статус проверки">
            {AGEEV.caveats.map((item, idx) => (
              <p key={idx}>{item}</p>
            ))}
          </EditorialNote>
          <p className="note mono" style={{ marginTop: 14 }}>
            Контрольные суммы обработанных целей: «Роман с кокаином» SHA-256 {sha(AGEEV.cocaineSha)} ·
            «Паршивый народ» SHA-256 {sha(AGEEV.parshivySha)}.
          </p>
        </div>

        <p className="verdict reveal">
          Гипотеза об авторстве В. В. Набокова стилометрией не поддержана: при строгом open-set
          контроле ровесник «Отчаяние» (1934) возвращается к Набокову, тогда как «Роман с кокаином»
          и все его части отклоняются. На равных блоках по 2 500 слов все семь независимых движков
          и контроль чистых букв единогласно подтверждают стилистическое единство «Романа с кокаином»
          и рассказа Марка Леви «Паршивый народ» (1934), в полном согласии с архивными данными.
        </p>

        <Sources
          label="Источники и контекст"
          items={AGEEV.sources}
          artifact="ageev"
          note="Показатели главы относятся к очищенной 8-авторской панели и прямому равнодлинному сравнению 18 блоков. Это поисковая (exploratory) проверка; архивные и текстологические основания остаются главным независимым аргументом."
        />
      </div>
    </section>
  );
}
