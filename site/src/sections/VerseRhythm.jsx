import ArticleContents from "../components/ArticleContents.jsx";
import MeterBar from "../components/MeterBar.jsx";
import Sources from "../components/Sources.jsx";
import { EditorialMetric, EditorialFigure, EditorialNote, Badge } from "@dmitrymake/rk-ui";
import { fmtScore, fmtP, fmtPct, fmtInt } from "../format.js";
import { VERSE } from "../segdata.js";

const sha = (s) => `${s.slice(0, 10)}…${s.slice(-6)}`;
const fmtSigned = (v, digits = 3) => `${v >= 0 ? "+" : ""}${fmtScore(v, digits)}`;
const fmtIctusTriple = (p1, p2, p3) =>
  `${fmtScore(p1, 3)} / ${fmtScore(p2, 3)} / ${fmtScore(p3, 3)}`;

export default function VerseRhythm() {
  const c = VERSE.corpus;
  const g0 = VERSE.gS0;
  const g1 = VERSE.gS1;
  const g5 = VERSE.gS5;
  const h0 = VERSE.h0Prime;
  const h1 = VERSE.h1;
  const h2 = VERSE.h2;
  const h3 = VERSE.h3;
  const w = VERSE.wBaseline;
  const primaryH2 = h2.contrasts.find((r) => r.role === "primary");
  const rhymeH2 = h2.contrasts.find((r) => r.role === "secondary_with_rhyme");
  const h1Full = h1.slices.find((s) => s.id === "H1_full");
  const h1Lex = h1.slices.find((s) => s.id === "H1_sensitivity_zero_ambig_mono_and_opt_fw");
  const yazykov = VERSE.poets.find((p) => p.id === "yazykov");
  const fet = VERSE.poets.find((p) => p.id === "fet");
  const maxAbsH2Bits = Math.max(...VERSE.poets.map((p) => Math.abs(p.h2_delta_bits)));
  const maxG0Diff = Math.max(...g0.anchors.map((a) => a.max_abs_diff));
  const minP2 = Math.min(...VERSE.poets.map((p) => p.p2));
  const maxP2 = Math.max(...VERSE.poets.map((p) => p.p2));
  const maxP3Poet = VERSE.poets[VERSE.poets.length - 1];

  return (
    <section className="section" id="verse">
      <div className="wrap flow">
        <div className="section-head reveal">
          <p className="eyebrow">Стиховедение · русский Я4 XIX века</p>
          <h1>Ритм русского Я4: сколько авторского сигнала поверх Stylo?</h1>
          <p className="prose lead muted">
            Русская стиховедческая школа К. Ф. Тарановского и М. Л. Гаспарова показала, что
            профиль ударности четырёхстопного ямба (Я4) меняется от эпохи к эпохе и от поэта к поэту.
            Проверяем на {fmtInt(c.qualifying_poets_K)} поэтах XIX века ({fmtInt(c.total_qualifying_units)}{" "}
            независимых единиц, {fmtInt(c.total_i4_lines)} строк Я4), сколько независимого
            авторского сигнала несёт чистая ритмика сверх эпохи, объёма, источника и прозаических
            признаков Stylo — без использования рифмы.
          </p>
        </div>

        <ArticleContents
          chapter="verse"
          items={[
            ["verse-section-1", "Корпус, конвенция односложников и калибровка по Тарановскому"],
            ["verse-section-2", "Верификация сканера (S1_v3), транскрипции и пограничный H0′"],
            ["verse-section-3", "Чистый сигнал ритма сверх эпохи, объёма и источника (H1)"],
            ["verse-section-4", "Прирост поверх Stylo без рифмы (H2) и условная независимость (H3)"],
            ["verse-section-5", "Профили 20 поэтов против языкового фона прозы (W)"],
            ["verse-section-6", "Границы вывода и честные оговорки"],
          ]}
        />

        {/* ── 01 / ПОСТАНОВКА, КОНВЕНЦИЯ И КАЛИБРОВКА ── */}
        <div className="module reveal flow">
          <p className="eyebrow" style={{ color: "var(--icon-blue)" }}>01 / Конвенция и калибровка G_S0</p>
          <h2 id="verse-section-1" style={{ marginTop: 0 }}>
            46-клитичная конвенция движка и воспроизведение таблиц Тарановского
          </h2>
          <p className="prose muted">
            Из {fmtInt(c.total_poets_harvested)} собранных русских поэтов XIX века порог квалификации
            прошли {fmtInt(c.qualifying_poets_K)} ({fmtInt(c.total_qualifying_units)} независимых
            единиц, включая {fmtInt(c.standalone_units)} отдельных произведений длиной ≥ 100 строк;{" "}
            {fmtInt(c.clean_dated_units)}/{fmtInt(c.total_qualifying_units)} единиц имеют чистую
            датировку без шумных дат сборников). Статус после холодного аудита:{" "}
            <strong style={{ color: "var(--text)" }}>{VERSE.epistemicStatusRu}</strong>.
          </p>
          <p className="prose muted">
            Ключевая методологическая точность: все измерения выполнены при{" "}
            <strong style={{ color: "var(--text)" }}>конвенции односложников движка</strong>{" "}
            (46 проклитик и энклитик безударны даже на сильной позиции, остальные односложники на
            икте ударны). Холодный аудит показал, что именно эта конвенция воспроизводит все{" "}
            {fmtInt(g0.n_primary_within_0_035)} из {fmtInt(g0.n_primary_total)} опубликованных
            якорей Тарановского (1953) в пределах допуска {fmtScore(g0.tolerance, 3)} (фактически
            до {fmtScore(maxG0Diff, 4)}), тогда как буквальная
            схема прим. 17 Ю. М. и М. Ю. Лотманов (1986) нарушает 4 из 5 якорей. Это{" "}
            <strong style={{ color: "var(--text)" }}>калибровка движка</strong>, а не независимый
            отложенный тест.
          </p>
        </div>

        <div className="grid cols-2 reveal">
          <EditorialMetric
            label="Прирост ритма поверх Stylo (без рифмы)"
            value={`${fmtSigned(primaryH2.gain_bits, 3)} бита`}
            accent="var(--gold)"
            hint={`95% CI [${fmtScore(primaryH2.gain_ci95[0], 3)}; ${fmtScore(primaryH2.gain_ci95[1], 3)}] · ${primaryH2.poets_positive} поэтов · модельно-относительный OOF`}
          />
          <EditorialMetric
            label="Макро-полнота (20 поэтов, шанс 5%)"
            value={`${fmtScore(primaryH2.macro_base, 3)} → ${fmtScore(primaryH2.macro_aug, 3)}`}
            accent="var(--icon-blue)"
            hint={`+${(primaryH2.delta_macro * 100).toFixed(1)} п.п. без рифмы · p = ${fmtP(primaryH2.p_obuchowski_h0)} · с рифмой ${fmtScore(rhymeH2.macro_aug, 3)}`}
          />
          <EditorialMetric
            label="Условная независимость H3a (REFIT-β)"
            value={`${fmtSigned(h3.h3a_top1_obs_bits, 3)} vs ${fmtSigned(h3.h3a_top1_null_mean, 3)}`}
            accent="var(--success)"
            hint={`бит внутри страт Stylo · p = ${fmtP(h3.h3a_top1_p)} · ${fmtPct(h3.rhythm_acc_when_stylo_wrong, 1)} при ошибке Stylo`}
          />
          <EditorialMetric
            label="Чистый ритм H1 (F_Ictus_9 WD9)"
            value={fmtScore(h1Full.wd9_oof, 3)}
            accent="var(--gold)"
            hint={`DM ${fmtScore(h1Full.dm_oof, 3)} · словарные икты ${fmtScore(h1Lex.wd9_oof, 3)} · cond = ${fmtScore(c.f_ictus_9_cond, 2)}`}
          />
        </div>

        <div className="module reveal flow">
          <EditorialFigure
            label="Таблица 1"
            caption={`Калибровка G_S0 по пяти опубликованным якорям К. Ф. Тарановского (1953) (допуск ${fmtScore(g0.tolerance, 3)}). По формам I–VI «Евгения Онегина» макс. расхождение равно ${fmtScore(g0.onegin_forms_max_diff, 4)}; диагностика Языкова: p3 = ${fmtScore(g0.yazykov_p3_overall, 4)} на ${fmtInt(g0.yazykov_lines)} строках (минимум среди 20 поэтов).`}
          >
            <div className="table-scroll" tabIndex={0} role="region" aria-label="Калибровка G_S0 по якорям Тарановского">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Якорь (Тарановский 1953)</th>
                    <th scope="col">Строк</th>
                    <th scope="col">Движок (p1 / p2 / p3)</th>
                    <th scope="col">Эталон</th>
                    <th scope="col">Макс. |Δ| (46-клит.)</th>
                    <th scope="col">Букв. прим. 17 (аудит)</th>
                  </tr>
                </thead>
                <tbody>
                  {g0.anchors.map((row) => (
                    <tr key={row.id}>
                      <th scope="row">{row.label}</th>
                      <td className="mono">{fmtInt(row.n_lines)}</td>
                      <td className="mono">
                        {row.coords === "p2"
                          ? `p2 = ${fmtScore(row.obs_p2, 4)}`
                          : fmtIctusTriple(row.obs_p1, row.obs_p2, row.obs_p3)}
                      </td>
                      <td className="mono">
                        {row.coords === "p2"
                          ? `p2 = ${fmtScore(row.ref_p2, 3)}`
                          : fmtIctusTriple(row.ref_p1, row.ref_p2, row.ref_p3)}
                      </td>
                      <td className="mono">
                        <strong>{fmtScore(row.max_abs_diff, 4)}</strong>
                      </td>
                      <td className="mono">
                        {row.audit_literal_fn17_approx_diff !== undefined
                          ? fmtScore(row.audit_literal_fn17_approx_diff, 3)
                          : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </EditorialFigure>
        </div>

        <hr className="rule reveal" />

        {/* ── 02 / G_S1, G_S5 И ПОГРАНИЧНЫЙ H0' ── */}
        <div className="module reveal flow">
          <p className="eyebrow" style={{ color: "var(--icon-blue)" }}>02 / Верификация и внутриэпохальный контроль</p>
          <h2 id="verse-section-2" style={{ marginTop: 0 }}>
            Свежие 400 строк (G_S1), транскрипции (G_S5) и пограничный H0′
          </h2>
          <p className="prose muted">
            На свежей выборке S1_v3 из {fmtInt(g1.n_items)} строк (0 пересечений со старыми
            отладочными наборами, пройдены {fmtInt(g1.criteria_passed)}/{fmtInt(g1.criteria_total)}{" "}
            критериев) сканер согласуется со слепым прибором A на{" "}
            <strong style={{ color: "var(--text)" }}>{fmtPct(g1.acc_vs_A, 2)}</strong> (n ={" "}
            {fmtInt(g1.n_vs_A)}, нижняя 90%-граница {fmtPct(g1.lower90_vs_A, 2)}; на неузнанных
            строках {fmtPct(g1.acc_unrecognized_A, 2)}), а со словарно-морфологическим прибором B
            без LLM и без RUAccent — на {fmtPct(g1.acc_vs_B, 2)} (n = {fmtInt(g1.n_vs_B)}; на
            пиррихиях {fmtPct(g1.acc_vs_B_pyrrhic, 2)}, межприборный Gwet AC1 ={" "}
            {fmtScore(g1.gwet_ac1_pyrrhic, 4)}). Ложный приём строк не-Я4 на этапе детекции размера
            составляет {fmtPct(g1.stage1_non_i4_false_accept, 2)}, смещение профиля p1/p2/p3 —{" "}
            {fmtScore(g1.bias_p1, 4)} / {fmtScore(g1.bias_p2, 4)} / {fmtScore(g1.bias_p3, 4)}.
          </p>
          <p className="prose muted">
            В тесте G_S5 на {fmtInt(g5.m_pairs)} парах поэм ({fmtInt(g5.n_poets)} поэтов, Викитека
            против az.lib.ru) ритмический профиль почти не зависит от цифровой транскрипции:
            максимальное среднее отклонение иктов{" "}
            <strong style={{ color: "var(--text)" }}>{fmtScore(g5.ictus6_max_mean_diff, 5)}</strong>,
            тогда как содержательная редакционная пунктуация (без типографики и внутрисловных
            дефисов) дрейфует в {fmtScore(g5.punct_vs_ictus_ratio, 2)}× сильнее (Уилкоксон p ={" "}
            {fmtP(g5.punct_wilcoxon_p)}, {fmtInt(g5.punct_pairs_gt_ictus)}/{fmtInt(g5.m_pairs)} пар).
            При этом внутриэпохальная проверка дисперсии автора H0′ (точный Harville REML, паритет со
            statsmodels {h0.primary.statsmodels_diff.toExponential(1)}) оказывается{" "}
            <strong style={{ color: "var(--text)" }}>пограничной</strong>:
          </p>

          <EditorialFigure
            label="Таблица 2"
            caption="Внутриэпохальная дисперсия автора H0′ (REML со случайным эффектом поэта при контроле года создания; порог гейта — минимум 2 из 3 иктов p1–p3 с нижней 95%-границей > 0.05). Устойчиво во всех четырёх вариантах держится только I икт (p1)."
          >
            <div className="table-scroll" tabIndex={0} role="region" aria-label="Результаты H0 prime REML по четырём вариантам выборки">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Вариант выборки</th>
                    <th scope="col">Единиц / поэтов</th>
                    <th scope="col">I икт (p1)</th>
                    <th scope="col">II икт (p2)</th>
                    <th scope="col">III икт (p3)</th>
                    <th scope="col">Порог (≥ 2/3)</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <th scope="row">{h0.primary.label}</th>
                    <td className="mono">{fmtInt(h0.primary.n_units)} / {fmtInt(h0.primary.n_poets)}</td>
                    <td className="mono">
                      <strong>{fmtScore(h0.primary.p1_icc, 3)}</strong> [{fmtScore(h0.primary.p1_ci95[0], 3)}; {fmtScore(h0.primary.p1_ci95[1], 3)}]
                    </td>
                    <td className="mono">
                      {fmtScore(h0.primary.p2_icc, 3)} [{fmtScore(h0.primary.p2_ci95[0], 3)}; {fmtScore(h0.primary.p2_ci95[1], 3)}]
                    </td>
                    <td className="mono">
                      {fmtScore(h0.primary.p3_icc, 3)} [{fmtScore(h0.primary.p3_ci95[0], 3)}; {fmtScore(h0.primary.p3_ci95[1], 3)}]
                    </td>
                    <td><Badge tone="success">{h0.primary.passed_coords}/3 · проходит</Badge></td>
                  </tr>
                  <tr>
                    <th scope="row">{h0.no_translations.label}</th>
                    <td className="mono">{fmtInt(h0.no_translations.n_units)} / {fmtInt(h0.no_translations.n_poets)}</td>
                    <td className="mono">
                      <strong>{fmtScore(h0.no_translations.p1_icc, 3)}</strong> [{fmtScore(h0.no_translations.p1_ci95[0], 3)}; {fmtScore(h0.no_translations.p1_ci95[1], 3)}]
                    </td>
                    <td className="mono">
                      {fmtScore(h0.no_translations.p2_icc, 3)} [{fmtScore(h0.no_translations.p2_ci95[0], 4)}; {fmtScore(h0.no_translations.p2_ci95[1], 3)}]
                    </td>
                    <td className="mono">
                      {fmtScore(h0.no_translations.p3_icc, 3)} [{fmtScore(h0.no_translations.p3_ci95[0], 3)}; {fmtScore(h0.no_translations.p3_ci95[1], 3)}]
                    </td>
                    <td><Badge tone="warning">{h0.no_translations.passed_coords}/3 · не проходит</Badge></td>
                  </tr>
                  {h0.audit_sensitivity_variants.map((v) => (
                    <tr key={v.id}>
                      <th scope="row">{v.label}</th>
                      <td className="mono">{fmtInt(v.n_units)} / {fmtInt(v.n_poets)}</td>
                      <td className="mono"><strong>lo = {fmtScore(v.p1_lo, 3)}</strong></td>
                      <td className="mono">lo = {fmtScore(v.p2_lo, 4)}</td>
                      <td className="mono">lo = {fmtScore(v.p3_lo, 3)}</td>
                      <td><Badge tone="warning">{v.passed_coords}/3 · не проходит</Badge></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </EditorialFigure>
        </div>

        <hr className="rule reveal" />

        {/* ── 03 / H1 ЧИСТЫЙ СИГНАЛ РИТМА ── */}
        <div className="module reveal flow">
          <p className="eyebrow" style={{ color: "var(--icon-blue)" }}>03 / Основная проверка H1</p>
          <h2 id="verse-section-3" style={{ marginTop: 0 }}>
            Авторский сигнал в чистом ритме сверх десятилетия, объёма и источника
          </h2>
          <p className="prose muted">
            Чтобы снять мультиколлинеарность прежнего 6-мерного базиса (max VIF{" "}
            {fmtScore(c.old_f_ictus_6_max_vif, 1)}), используется 9-мерный базис F_Ictus_9 (ударность
            p1–p3 и 6 вероятностей словоразделов: число обусловленности {fmtScore(c.f_ictus_9_cond, 2)},
            max VIF {fmtScore(c.f_ictus_9_max_vif, 2)}) вместе с байесовской моделью ритмических форм
            M_DM_Forms. Перестановки выполняются строго внутри ячеек «десятилетие × длина × источник»
            с полным LOO-переобучением моделей на каждой итерации. На всех четырёх основных срезах и
            при исключении спорных односложников (только словарно однозначные икты) чистый ритм
            существенно превосходит случайный шанс.
          </p>

          <EditorialFigure
            label="Таблица 3"
            caption={`Макро-полнота (OOF) и перестановочный p-value с честным LOO-переобучением (B = 1 000) внутри ячеек «десятилетие × длина × источник». ${h1.dm_tau0_audit_note}`}
          >
            <div className="table-scroll" tabIndex={0} role="region" aria-label="Результаты H1 по семи срезам">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Срез выборки</th>
                    <th scope="col">Поэтов / ед.</th>
                    <th scope="col">Шанс</th>
                    <th scope="col">M_DM_Forms</th>
                    <th scope="col">p (DM LOO)</th>
                    <th scope="col">F_Ictus_9 WD9</th>
                    <th scope="col">p (WD9 LOO)</th>
                  </tr>
                </thead>
                <tbody>
                  {h1.slices.map((row) => (
                    <tr key={row.id}>
                      <th scope="row">
                        {row.role === "primary_iut" ? <strong>{row.label}</strong> : row.label}
                      </th>
                      <td className="mono">{fmtInt(row.n_poets)} / {fmtInt(row.n_units)}</td>
                      <td className="mono">{fmtScore(row.chance, 3)}</td>
                      <td className="mono">{fmtScore(row.dm_oof, 4)}</td>
                      <td className="mono">{fmtP(row.dm_perm_p_loo_1k)}</td>
                      <td className="mono"><strong>{fmtScore(row.wd9_oof, 4)}</strong></td>
                      <td className="mono">{fmtP(row.wd9_perm_p_loo_1k)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </EditorialFigure>
        </div>

        <hr className="rule reveal" />

        {/* ── 04 / H2 И H3 ПОВЕРХ STYLO БЕЗ РИФМЫ ── */}
        <div className="module reveal flow">
          <p className="eyebrow" style={{ color: "var(--icon-blue)" }}>04 / Аддитивность H2 и условная независимость H3</p>
          <h2 id="verse-section-4" style={{ marginTop: 0 }}>
            Чистый ритм добавляет +{fmtScore(primaryH2.gain_bits, 2)} бита поверх Stylo без рифмы
          </h2>
          <p className="prose muted">
            Главный вопрос для стилометрии — не сводится ли ритмический сигнал к тому, что уже
            захватывают служебные слова и символьные n-граммы Stylo? Вложенный байесовский
            лог-стекинг на {fmtInt(c.total_qualifying_units)} единицах показывает: добавление чистого
            ритма Я4 (F_Ictus_9 + DM, <strong style={{ color: "var(--text)" }}>без рифмы</strong>)
            поверх полного Stylo повышает OOF логарифмический счёт на{" "}
            <strong style={{ color: "var(--text)" }}>
              {fmtSigned(primaryH2.gain_bits, 4)} бита [{fmtScore(primaryH2.gain_ci95[0], 4)};{" "}
              {fmtScore(primaryH2.gain_ci95[1], 4)}]
            </strong>{" "}
            у {primaryH2.poets_positive} поэтов (единственный минус — {fet.name},{" "}
            {fmtSigned(fet.h2_delta_bits, 3)} бита на {fmtInt(fet.n_units)} единицах) и поднимает
            макро-полноту с {fmtScore(primaryH2.macro_base, 4)} до {fmtScore(primaryH2.macro_aug, 4)}{" "}
            (+{fmtInt(primaryH2.n_improved)} улучшений против −{fmtInt(primaryH2.n_worsened)}{" "}
            ухудшений, Обуховский–МакНемар p = {fmtP(primaryH2.p_obuchowski_h0)}).
          </p>

          <EditorialFigure
            label="Таблица 4"
            caption={`${h2.epistemic_note} Справочная одиночная макро-полнота: Stylo ${fmtScore(h2.standalone.stylo_real, 3)}, чистый ритм (F_Ictus_9 + DM) ${fmtScore(h2.standalone.rhythm_ictus9_dm, 3)}, рифма ${fmtScore(h2.standalone.rhyme_craft, 3)}, служебные слова FW-399 ${fmtScore(h2.standalone.stylo_fw_399, 3)}.`}
          >
            <div className="table-scroll" tabIndex={0} role="region" aria-label="Контрасты H2 поверх Stylo">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Контраст</th>
                    <th scope="col">Прирост OOF, бит [95% CI]</th>
                    <th scope="col">Поэтов +</th>
                    <th scope="col">Макро-полнота</th>
                    <th scope="col">p (Обуховский H0)</th>
                  </tr>
                </thead>
                <tbody>
                  {h2.contrasts.map((row) => (
                    <tr key={row.id}>
                      <th scope="row">
                        {row.role === "primary" ? <strong>{row.label}</strong> : row.label}
                      </th>
                      <td className="mono">
                        <strong>{fmtSigned(row.gain_bits, 4)}</strong> [{fmtScore(row.gain_ci95[0], 3)}; {fmtScore(row.gain_ci95[1], 3)}]
                      </td>
                      <td className="mono">{row.poets_positive}</td>
                      <td className="mono">
                        {fmtScore(row.macro_base, 3)} → <strong>{fmtScore(row.macro_aug, 3)}</strong>
                      </td>
                      <td className="mono">{fmtP(row.p_obuchowski_h0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </EditorialFigure>

          <p className="prose muted">
            Условная перестановка H3a (REFIT-β, B = 1 000, переобучение весов β ≥ 0 на каждой
            перестановке строго внутри страт с одинаковым top-1 ответом Stylo) подтверждает, что
            прирост не сводится к известному предсказанию Stylo: наблюдаемые{" "}
            <strong style={{ color: "var(--text)" }}>{fmtSigned(h3.h3a_top1_obs_bits, 4)} бита</strong>{" "}
            против нулевого среднего {fmtSigned(h3.h3a_top1_null_mean, 4)} (p95 ={" "}
            {fmtScore(h3.h3a_top1_null_p95, 4)}, p = {fmtP(h3.h3a_top1_p)}); в более тонких стратах
            «top-1 × запас уверенности» нулевое среднее равно {fmtSigned(h3.h3a_margin_null_mean, 4)}{" "}
            (p = {fmtP(h3.h3a_margin_p)}). На {fmtInt(h3.n_stylo_wrong)} единицах, где Stylo
            ошибается, чистый ритм верно угадывает поэта в{" "}
            <strong style={{ color: "var(--text)" }}>{fmtPct(h3.rhythm_acc_when_stylo_wrong, 1)}</strong>{" "}
            случаев. Вторичная поисковая диагностика H3b (линейное вычитание PCA-{fmtInt(h3.h3b_exploratory.n_pca)}{" "}
            служебных слов; обучающий R² = {fmtScore(h3.h3b_exploratory.in_sample_train_r2_mean, 3)},
            не cross-fitted) оставляет макро-полноту {fmtScore(h3.h3b_exploratory.macro_recall, 4)}{" "}
            (p = {fmtP(h3.h3b_exploratory.perm_p)}).
          </p>
        </div>

        <hr className="rule reveal" />

        {/* ── 05 / 20 ПОЭТОВ И ПРОЗАИЧЕСКАЯ БАЗА W ── */}
        <div className="module reveal flow">
          <p className="eyebrow" style={{ color: "var(--icon-blue)" }}>05 / Профили 20 поэтов (описательный срез)</p>
          <h2 id="verse-section-5" style={{ marginTop: 0 }}>
            От «языковского провала» к общему закону диссимиляции
          </h2>
          <p className="prose muted">
            Для ориентира (поисковая модель Колмогорова–Гаспарова W на {fmtInt(w.n_prose_texts)}{" "}
            прозаических текстах {w.decades}, {fmtInt(w.total_valid_pw)} фонетических слов)
            нейтральный речевой фон русского языка дал бы в Я4 ударность около p1 ≈{" "}
            {fmtScore(w.e8_p1, 3)}, p2 ≈ {fmtScore(w.e8_p2, 3)}, p3 ≈ {fmtScore(w.e8_p3, 3)}. Каждый
            из {fmtInt(c.qualifying_poets_K)} поэтов резко усиливает II икт ({fmtScore(minP2, 3)}–{fmtScore(maxP2, 3)}) и ослабляет III (от{" "}
            {fmtScore(yazykov.p3, 3)} у {yazykov.name} до {fmtScore(maxP3Poet.p3, 3)} у {maxP3Poet.name}), но сохраняет
            собственную геометрию иктов и вклад в стекинг поверх Stylo.
          </p>

          <EditorialFigure
            label="Таблица 5"
            caption={`Ритмические профили 20 квалифицировавшихся поэтов (отсортированы по p3 по возрастанию; 46-клитичная конвенция движка) и прирост лог-счёта Δ бит от добавления чистого ритма поверх Stylo. Верхняя строка W — поисковая база прозы (${fmtPct(w.word_share_kept, 1)} слов после фильтра длины синтагмы).`}
          >
            <div className="table-scroll" tabIndex={0} role="region" aria-label="Ритмические профили 20 поэтов XIX века">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Поэт</th>
                    <th scope="col">Ед. / строк</th>
                    <th scope="col">p1</th>
                    <th scope="col">p2</th>
                    <th scope="col">p3 (III икт)</th>
                    <th scope="col">Форма IV</th>
                    <th scope="col">H2 Δ бит</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <th scope="row"><em>Проза XIX в. (W, фон 8-сложн.)</em></th>
                    <td className="mono">{fmtInt(w.n_prose_texts)} текстов</td>
                    <td className="mono">{fmtScore(w.e8_p1, 3)}</td>
                    <td className="mono">{fmtScore(w.e8_p2, 3)}</td>
                    <td className="mono">{fmtScore(w.e8_p3, 3)}</td>
                    <td className="mono">—</td>
                    <td className="mono">—</td>
                  </tr>
                  {VERSE.poets.map((p) => (
                    <tr key={p.id}>
                      <th scope="row">
                        {p.id === "yazykov" || p.id === "pushkin" ? <strong>{p.name}</strong> : p.name}
                      </th>
                      <td className="mono">{fmtInt(p.n_units)} / {fmtInt(p.n_i4_lines)}</td>
                      <td className="mono">{fmtScore(p.p1, 3)}</td>
                      <td className="mono">{fmtScore(p.p2, 3)}</td>
                      <td className="mono">
                        {fmtScore(p.p3, 3)}{" "}
                        <MeterBar value={p.p3} max={0.6} accent={p.id === "yazykov" ? "var(--gold)" : "var(--icon-blue)"} />
                      </td>
                      <td className="mono">{fmtScore(p.F4_1101, 3)}</td>
                      <td className="mono">
                        <strong style={{ color: p.h2_delta_bits >= 0 ? "var(--text)" : "var(--danger, var(--muted))" }}>
                          {fmtSigned(p.h2_delta_bits, 2)}
                        </strong>{" "}
                        <MeterBar
                          value={Math.abs(p.h2_delta_bits)}
                          max={maxAbsH2Bits}
                          accent={p.h2_delta_bits >= 0 ? "var(--success)" : "var(--gold)"}
                        />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </EditorialFigure>
        </div>

        {/* ── 06 / ГРАНИЦЫ ВЫВОДА И ОГОВОРКИ ── */}
        <div className="module reveal">
          <h2 id="verse-section-6">Границы вывода и честные оговорки</h2>
          <EditorialNote title="Эпистемический статус и обязательные оговорки">
            {VERSE.caveats.map((item, idx) => (
              <p key={idx}>{item}</p>
            ))}
          </EditorialNote>
          <p className="note mono" style={{ marginTop: 14 }}>
            Контрольные суммы v3.3 ({fmtInt(VERSE.integrity.cold_audit_blockers)} блокеров аудита,{" "}
            {fmtInt(VERSE.integrity.unit_tests_passed)}/{fmtInt(VERSE.integrity.unit_tests_passed)}{" "}
            тестов): движок {sha(VERSE.integrity.verse_engine_v3_sha256)} · харнесс{" "}
            {sha(VERSE.integrity.harness_v3_3_sha256)} · корпус{" "}
            {sha(VERSE.integrity.corpus_v3_3_clean_dated_sha256)} · RUAccent{" "}
            {VERSE.integrity.ruaccent_version} ({sha(VERSE.integrity.hf_commit_sha)}).
          </p>
        </div>

        <p className="verdict reveal">
          При 46-клитичной конвенции односложников движка (откалиброванной по пяти якорям
          Тарановского с точностью до {fmtScore(maxG0Diff, 3)}) чистая ритмика русского четырёхстопного ямба XIX века
          несёт независимый авторский сигнал сверх эпохи, объёма, источника и прозаических признаков
          Stylo без рифмы: +{fmtScore(primaryH2.gain_bits, 2)} бита на единицу у {primaryH2.poets_positive}{" "}
          поэтов и рост макро-полноты с {fmtScore(primaryH2.macro_base, 3)} до{" "}
          {fmtScore(primaryH2.macro_aug, 3)} (p = {fmtP(primaryH2.p_obuchowski_h0)}). При этом
          внутриэпохальный контроль H0′ остаётся пограничным (устойчиво подтверждён только I икт p1),
          открытый open-set режим H4 требует расширения панели до K ≥ {fmtInt(c.h4_required_K)} поэтов,
          а выводы ограничены четырёхстопным ямбом XIX века.
        </p>

        <Sources
          label="Источники и артефакты"
          items={VERSE.sources}
          artifact="verse"
          note="Все числа главы загружены из сводного машинного артефакта docs/cases/verse_gasparov_taranovsky_v3_3.json (без сырых стихотворных текстов). Статус: CONFIRMATORY по правилам v2.3; H0′ пограничный; конвенция движка."
        />
      </div>
    </section>
  );
}
