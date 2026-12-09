# Presentation script: "Same job, higher wage?" (9 slides, about 7 minutes; about 6 with the cuts below)

Follows the 9-slide PDF deck. Backup slides 10–17 are not presented; they're for questions.
Numbers in **bold** are the ones to say clearly.

| Slide | Speaker | Time |
|---|---|---|
| 1 · The data | Shivam | ~60 s |
| 2 · Problem statement | Umar | ~55 s |
| 3 · Data preparation | Ramanujan | ~55 s |
| 4 · EDA | Saanvi | ~45 s |
| 5 · Test 1 | Mayank | ~50 s |
| 6 · Test 2 | Mayank | ~45 s |
| 7 · Test 3 | Umar | ~45 s |
| 8 · Test 4 | Umar | ~35 s |
| 9 · Conclusion | Shivam | ~60 s |

---

## Slide 1 · The data (Shivam, ~60 s)

Good morning. We're Ramanujan et al., and our project asks: **for the same job, do US employers file Australian workers differently from H-1B workers?**

Our data is six years of **Labor Condition Applications** from the US Department of Labor, via Kaggle: about **four million rows**. Each row is one employer asking to hire a foreign worker. It records the job, where the person will work, the prevailing wage, and the Department of Labor's decision.

After encoding, our 80% exploration set alone is **3.18 million rows times 210 columns**, which is **667 million**, far past the three million requirement.

Three features matter most. First, the **prevailing wage**: the legal minimum pay, set from the job, the area and the experience level. **The visa is not an input.** Second, the **visa class**: H-1B, open to any nationality, is **97.6%** of filings; E-3, only for Australians, is **2%**. Third, the **decision**, certified or denied, where only **0.87%** are denied.

*Handover:* "Umar will explain our problem statements."

---

## Slide 2 · Problem statement (Umar, ~55 s)

We have two problem statements.

**P1, our primary question:** for the same occupation, state and year, is the prevailing wage on Australian E-3 filings different from H-1B, and does that gap survive **inside the same employer**? It could go either way. The visa isn't an input to the prevailing wage, so "no difference" is the natural null hypothesis.

**P2:** at employers of the same size, are E-3 filings denied more or less often than H-1B, and within the same employer? E-3 is denied **5.8 times** as often, but half of E-3 filings come from small employers, who are denied most. So size could explain it, or not.

These aren't obvious questions. The obvious ones read one column at a time: top filers, top jobs, approval rate, wage growth. Ours hold job, place and year fixed, and then the employer.

*Handover:* "Ramanujan will show how we prepared the data."

---

## Slide 3 · Data preparation (Ramanujan, ~55 s)

Before exploring anything, we split the data: **80/20, seed 42, grouped by employer**, so no employer appears in both parts. All cleaning rules were fitted on the 80% and applied **unchanged** to the 20%.

Our main rule: **we never drop a row**. A bad wage is blanked, not the row, because the decision is still valid. So **zero rows lost**. We blanked **21,680** impossible or extreme wages, only **0.8%**. We fixed **427** wrong pay units, like an "hourly" wage of 46,301. Wages went from **zero-to-a-billion** to **$15k to $462k**. And **1,769** occupation spellings became **1,123**.

The change that mattered most: one key per employer. **255,125 name spellings became 165,799 employers.** Tests 2 and 4 compare within the same employer, which is impossible if Infosys counts as five different firms. It also drives the split and how we count errors.

*Handover:* "Saanvi will show what we found in the data."

---

## Slide 4 · EDA (Saanvi, ~45 s)

All EDA used only the 80% exploration set.

To compare like with like, we use a **relative wage**: each filing's wage compared with the median for the same occupation, state and year.

**Left:** Australians sit above comparable jobs at **every employer size**: about **+13%** at mid-sized and large employers, against **+1 to +3%** for H-1B. Overall, **E-3 +8.8%, H-1B +1.6%**. That became P1.

**Right:** E-3 is denied **4.5%** of the time against **0.8%** for H-1B, and it's denied more in **every size group**, not just at the small employers who are denied most. So the question for P2 is how much of the gap employer size explains.

*Handover:* "Mayank will take you through the tests."

---

## Slide 5 · Test 1 (Mayank, ~50 s)

Test 1: for the same occupation, state and year, is the E-3 wage different? H₀ is beta equals zero, two-sided, alpha 0.05 with a Holm correction across our four tests.

We use a regression with one level per cell. That's a two-sample comparison inside each of **2,729 cells**, then averaged, so job, place and year can't create the gap. Errors are **clustered by employer**, because one employer's filings are near-copies.

On **408,671 filings**: **t = 13.7, p about 10⁻⁴²**, so we reject H₀. The gap is **+9.1%**, with a 95% CI of **7.7 to 10.5**, entirely above our **5%** threshold for a meaningful difference.

**In plain words: same job, same place, same year, Australians are filed about 9% higher.**

---

## Slide 6 · Test 2 (Mayank, ~45 s)

Test 2: does the gap survive **inside the same employer**? It's the same test, with cells now employer by occupation by state by year. That covers **695 employers** who file both visas for the same job, **71,060 filings**.

**t = 9.2, p about 10⁻¹⁹**: reject. The gap is **+6.8%**, with a CI of **5.3 to 8.3**, about three-quarters of Test 1. So it isn't only *which* employers hire Australians; the **same employer** files them higher.

One honest caveat: counting each employer once gives **+5.3%**, with a CI overlapping 5%, and the **median employer is only +1.5%**. The premium is real, but **concentrated in some employers**.

*Handover:* "Umar has the denial results."

---

## Slide 7 · Test 3 (Umar, ~45 s)

Test 3: at employers of the **same size and year**, is E-3 denied more or less often? Two-sided.

The outcome is 0 or 1, so the same regression gives the gap directly in **percentage points**, the unit of our **0.5-point** threshold. Cells are size group by year, the confounder EDA found. Logistic regression and CMH checks agree, with an odds ratio of about **3.8**.

On **791,227 filings**: **t = 14.1, p about 10⁻⁴⁴**, reject. The gap is **+3.8 points**, with a CI of **3.26 to 4.31**, far past 0.5.

Size explains only **17%** of the raw gap and doesn't reverse it, so there's **no Simpson's paradox**.

---

## Slide 8 · Test 4 (Umar, ~35 s)

Test 4: does the denial gap survive **inside the same employer and year**? That's **1,547 employers** filing both visas, **382,911 filings**.

**t = 3.4, p = 0.0006**: reject. But the estimate is only **+0.51 points**, with a CI of **0.22 to 0.81**, straddling our 0.5 threshold. So it's **possibly too small**: we can't tell whether it matters.

The real message is the drop from **3.8 points to 0.5**. **86% of the denial gap is about which employers file E-3**, not how the same employer is treated.

*Handover:* "Shivam will conclude."

---

## Slide 9 · Conclusion (Shivam, ~60 s)

To conclude, **what the data supports:** for the same job, place and year, Australians are filed about **9% higher**, and even the same employer still files them about **7% higher**. On denials, E-3 is denied **3.8 points more** at employers of the same size.

**What it doesn't support:**
- It doesn't show that the **visa causes** this, because we don't see workers' experience or education.
- It doesn't show that a **typical** employer files Australians much higher: the median gap is only **1.5%**.
- It doesn't show that the denial gap **inside the same employer** matters.

**Is it large enough to matter?** Yes for Tests 1 and 3. Test 2 clears our bar only on the main test, and for Test 4 we can't tell.

**One limitation:** the Department of Labor sets wages per **metro area**, but we only know the **state**. Australians working in pricier cities could explain part of the wage gap.

Thank you. We're happy to take questions.

---

## Timing and cuts
At a normal pace (~150 words a minute) the full script is about **7 minutes**. To get to about **6 minutes**, make these cuts (~150 words):
- Slide 1: drop the "Good morning…" question line (slide 2 asks it anyway) and "far past the three million requirement".
- Slide 2: drop the last paragraph ("These aren't obvious questions…").
- Slide 3: drop the "hourly wage of 46,301" example and the last sentence about the split.
- Slide 5: drop "2,729 cells" and "alpha 0.05 with a Holm correction across our four tests".
- Slide 7: drop the logistic and CMH sentence (it's on backup slide 11).
- Slide 9: drop the "Is it large enough to matter?" line.

Rehearse once with a timer; real pace varies a lot from person to person.

## Who answers which questions (backup slides)
| Question | Who | Backup slide |
|---|---|---|
| How does the test work? What is clustering or Holm? | Mayank | 10 |
| Is it robust? Do other tests agree? | Mayank | 11 |
| Year-by-year results | Umar | 13 |
| Why each cleaning step? Why keep duplicates? | Ramanujan | 14, 16 |
| The split and power | Shivam | 15 |
| Is the relative wage valid? | Saanvi | 16 |
| Why not Welch, Mann–Whitney or χ²? | Mayank | 17 |
