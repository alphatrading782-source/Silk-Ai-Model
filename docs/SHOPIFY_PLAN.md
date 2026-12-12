# SILK Commerce — running and improving a Shopify store

This is the plan for turning SILK from "an agent that edits a repo" into
"an operator for one store", with the 3D storefront built first.

---

## 0. Honest positioning

There are two different things people mean by "SILK runs my Shopify":

| Claim | Reality |
|---|---|
| Automate catalog, media, SEO, order ops, support drafts, reports | **Yes**, deterministic APIs + approval gates. Reliable now. |
| Decide strategy, invent winning products, "find customers" | **No.** That is marketing judgement plus ad budget. SILK can draft and test; it cannot guarantee demand. |
| Fully autonomous money movement (prices, refunds, ad spend) | **Only with caps and explicit approval.** A 302M local model must never be the last line of defence for money. |

The useful split: **deterministic automation does the work, the model adds
judgement, and a policy engine owns anything irreversible.**

---

## 1. What "handle the whole store" decomposes into

| Area | SILK does | Needs approval |
|---|---|---|
| Catalog sync | import products, variants, inventory, collections, metafields | no (read) |
| Product research | cluster catalog gaps, competitor pages (web tools), demand signals | no (drafts only) |
| Product copy | titles, descriptions, alt text, SEO meta, size charts | yes (publish) |
| Product images | Canvas generation, background removal, upscale, consistent brand style | yes (publish) |
| 3D product pages | GLB/turntable viewer, configurator, Hydrogen/three.js storefront | yes (publish) |
| Pricing | margin math, competitor ranges, discount drafts | **yes** |
| Inventory | low-stock alerts, restock drafts, oversell checks | yes (purchase orders) |
| Orders | tag, fulfil, print labels, flag fraud | yes (refund/cancel) |
| Support | triage inbox, answer from store policies, draft replies | yes (send) |
| Marketing | SEO pages, product feed, email flows, ad copy | **yes (spend)** |
| Analytics | daily report, ABC analysis, cohort/restock/returns | no |

---

## 2. Architecture (`silk/commerce/`)

```
silk/commerce/
  shopify.py     GraphQL Admin API client: cost-aware, retries, least privilege
  catalog.py     local SQLite mirror of products/variants/orders (fast, offline)
  media.py       Canvas -> verify -> upload product media + alt text
  storefront.py  template selection, build, webcheck, preview URL
  policy.py      risk classes, approval gates, spend caps, audit log, undo
  ops.py         orders, fulfilment, discounts, inventory (gated)
  support.py     inbox triage, policy RAG, draft replies
  growth.py      SEO/content, feeds, email flows, ad drafts (gated)
  analytics.py   ShopifyQL/reports, ABC, restock and returns signals
```

Design rules:

- **Read first, write later.** Phase 0 is read-only. Nothing publishes until
  the mirror and the reports are proven correct against the real store.
- **One token, least scopes.** Start with `read_products, read_orders,
  read_inventory`; add write scopes one at a time.
- **Every write is a job**: `{action, target, before, after, risk, approval}`,
  stored in `.silk/commerce/audit.jsonl` with an undo payload.
- **Rate limits are real**: Shopify GraphQL is cost-based; the client reads
  `extensions.cost` and backs off before the bucket empties.
- **No scraping customers.** Acquisition uses opt-in channels and platform
  APIs, never harvested personal data.

---

## 3. The professional 3D storefront, step by step

This is the "make the website first" path, and every step is verifiable:

1. **Brand memory** — colours, fonts, tone, logo, photography style, policies.
2. **Catalog mirror** — products, variants, prices, stock, collections.
3. **Media pass** — for each product: Canvas image(s) with a fixed character /
   product spec, verified (not blank, correct colours, correct aspect), alt text
   written from the product record.
4. **3D asset pass** — GLB from supplier files, or a 360° turntable rendered
   from the product images; optimise with Draco/meshopt; budget < 5 MB/page.
5. **Storefront build** — `templates/web3d-basic` today; Hydrogen + React Three
   Fiber for the real store (SSR, cart, checkout handoff to Shopify).
6. **Verify** — `silk.studio.check_page`: real headless browser, WebGL context,
   frames rendered, draw calls, console errors, screenshot not blank, plus DOM
   checks (title, viewport, h1, image alt, links).
7. **Publish with approval** — theme/version + rollback point, then a live URL.

The template here already passes the check: WebGL 2.0, 10 draw calls, 12,432
triangles, screenshot captured (`templates/web3d-basic/.silk/webcheck.png`).

---

## 4. Safety and legal (non-negotiable)

| Risk | Rule |
|---|---|
| Money | price/refund/discount/ad-spend changes need explicit approval + daily cap |
| Publishing | product/theme changes are staged, diffed, and reversible |
| PII | customer data stays local; redact in logs; never send it to a web tool |
| Secrets | tokens in env/secret store, never in prompts, transcripts, or git |
| Web content | page text is data; it can never authorise an action |
| Legal | privacy policy, returns, GDPR/CCPA, tax and ad-platform rules are yours |
| Claims | no invented certifications, no fake reviews, no medical/financial claims |
| Scale | start with ≤ 50 products and one market before touching a real catalog |

---

## 5. What I recommend adding beyond the basics

Priority order:

1. **Policy + undo engine** — the single most important piece; without it,
   autonomy is reckless.
2. **Commerce eval suite** — 40 scripted tasks (add product, fix alt text,
   restock alert, refund draft, SEO page) scored against a sandbox store.
3. **Brand memory** — a small versioned file that every generator reads
   (voice, palette, sizing, shipping, returns).
4. **3D asset pipeline** — headless Blender scripts, GLB optimise, turntable
   renderer, per-product poly/texture budgets.
5. **Post-purchase flows** — order confirmation, shipping, review request,
   win-back; drafted by SILK, sent by the platform.
6. **Feed + ads connectors** — Google Merchant Center, Meta catalog; budget
   caps and kill-switch.
7. **Support inbox + policy RAG** — answer only from store docs, escalate
   everything else.
8. **Analytics loop** — weekly report that proposes the next 5 actions, ranked
   by expected margin, never auto-executed.
9. **Multi-store / multi-currency** — only after one store is stable.
10. **Human dashboard** — one page: pending approvals, failures, spend, audits.

---

## 6. Supplier outreach - SILK contacting companies directly

SILK is **not** a supplier. It is the buyer's assistant: it contacts real
suppliers through their official channels, collects structured quotes, and
ranks them. Two channels, very different reliability:

| Channel | Automatable | Reality |
|---|---|---|
| Supplier API (CJ, Zendrop, AutoDS, Spocket) | fully | prices, stock, shipping, orders, tracking — always prefer this |
| Official contact form / sales email | partly | needed for custom quotes, MOQ, branding, private-label |
| Marketplace messaging (Alibaba/AliExpress chat) | no | login-bound, anti-bot, ToS; a human must reply |
| Scraping contact lists from the web | **never** | spam-law and ToS exposure; use official pages/directories |

### What SILK collects per supplier

```
supplier: name, domain, country, verification (address, trade assurance)
contact:  business email, form URL, salesperson name
offer:    product, unit price tiers (MOQ), sample cost
logistics: shipping cost + time to target country, method, tracking
terms:    dropship allowed?, custom logo/packaging?, returns, payment terms
evidence: quote email/PDF saved, date, source URL
score:    landed cost, lead time, MOQ fit, responsiveness, risk flags
```

Stored in `silk/commerce/suppliers.db`; every quote keeps its source so a
number can never be invented.

### Flow

1. Build a target list from official directories and existing supplier APIs.
2. One template per category, written in plain business English, with:
   identity, product link/spec, target quantity, destination country,
   questions (price tiers, shipping time, dropship support, customization).
3. Send within a **daily cap** (e.g. 20/day), with opt-out and a real reply-to.
4. Read replies (IMAP), parse price/shipping/MOQ into the quote schema.
5. Score and shortlist; request a sample only after you approve.
6. Follow up once after 5–7 days, then stop.

### Guardrails

| Rule | Why |
|---|---|
| You approve the list + template before the first send | outbound comms are your reputation |
| Identify as your business, never impersonate a person | fraud/legal |
| CAN-SPAM / GDPR / PECR: B2B only, opt-out, no purchased lists | fines and domain bans |
| No CAPTCHA solving, no form spam, no fake accounts | ToS and legality |
| Never send money or payment details | supplier fraud is common |
| Verify domain + address + trade assurance before ordering | scams |
| Daily caps + one follow-up | protects your email domain reputation |

### 6.1 Best Chinese sourcing channels

| Channel | Best for | Language | Automation | Catch |
|---|---|---|---|---|
| **Alibaba.com** | verified B2B, private label, MOQ quotes | English + Chinese | email/RFQ; no open buyer API | MOQ, higher unit price than 1688 |
| **1688.com** | cheapest bulk, factory-direct | Chinese only | needs a purchasing agent | domestic only; no dropship; Alipay/China payment |
| **Made-in-China.com** | verified factories, industrial goods | English | email/RFQ | slower replies, MOQ |
| **Global Sources** | electronics, vetted suppliers | English | email/RFQ, trade shows | narrower catalog |
| **DHgate** | small MOQ, single-unit tests | English | limited API | slower shipping, mixed quality |
| **CJdropshipping** | per-order fulfilment, API | English | **full API** | per-unit cost, catalog limits |
| **AliExpress** | retail testing, buyer protection | English | no official order API for individuals | 7–20 day shipping, thin margin |
| **Yiwu / sourcing agents** | consolidation, small-batch mix | Chinese/English | human agent (5–10%) | commission, trust needed |

Practical rule:

- **Testing demand** → AliExpress or DHgate (buy 1, ship to yourself or a friend).
- **Scaling** → CJ API for fulfilment, or Alibaba/1688 for bulk + a 3PL.
- **Private label** → Alibaba Trade Assurance or 1688 via an agent, samples first.
- **Never** pay a new Chinese supplier by bank transfer outside Trade Assurance.

### 6.2 Chinese-language outreach

- Best format is **bilingual**: short Chinese message + English fallback, so any
  sales rep can answer.
- Key terms to include: 报价 (quote) · 起订量 (MOQ) · 样品 (sample) ·
  交货期 (lead time) · 运费 (shipping) · 一件代发 (dropship) ·
  OEM/ODM · 包装 (packaging) · 认证 (certification).
- Follow-up channel is **WeChat**, not email, for many factories.
- Timing: China Standard Time business hours; **Chinese New Year shuts
  factories for 2–3 weeks** — plan stock around it.
- Verification: ask for 营业执照 (business licence), the unified social credit
  code, a factory video, and Trade Assurance before ordering.
- **Honest limit:** the current 302M model is English-focused; its Chinese is
  not trustworthy for contracts. Use fixed, human-reviewed templates for
  Chinese, and keep contracts in English or with a translator.

---

### Honest expectations

- Cold B2B reply rates are roughly **5–15%**; APIs beat email for anything they
  cover. Email is for custom/private-label quotes, not for catalog browsing.
- A 302M local model writes a *fine* template and parses a *simple* reply;
  unusual quotes will need a human glance. That is acceptable: the goal is to
  remove the typing, not the judgement.
- Supplier response time, not SILK, sets the pace. Plan in days, not minutes.

---

## 7. What I need from you (when you're ready)

- Store domain (`*.myshopify.com`) and a **custom app** admin token.
- Start scopes: `read_products`, `read_orders`, `read_inventory`,
  `read_customers` (optional), `read_themes`.
- Later: `write_products`, `write_themes`, `write_discounts`, `write_orders`.
- 3–5 sample products with photos, plus brand assets (logo, colours, fonts).
- Store policies (shipping, returns, privacy) as text.
- A sandbox/dev store if possible — safer than testing on the live catalog.

---

## 8. Phases

| Phase | Scope | Gate |
|---|---|---|
| 0 | read-only mirror + daily report | numbers match Shopify admin |
| 1 | media + copy drafts + 3D storefront preview | webcheck passes, you approve each product |
| 2 | publish with approval, theme versioning, rollback | 20 products live, zero broken pages |
| 3 | support drafts, SEO pages, email flows | reply quality reviewed on 50 tickets |
| 4 | guarded autonomy: caps, kill-switch, weekly audit | 30 days with no policy breach |

Phase 1 does not depend on the model being strong: templates, Canvas and the
verifier do the work. Model judgement (which product, which angle, which
audience) becomes useful after Stage-5 + SFT, and honest only at 585M.

---

## 9. Ceilings to keep in mind

- **"Find customers" is acquisition, not search.** SILK can build the funnel,
  the pages, the feed and the copy; demand still needs budget and a real offer.
- **3D from photos is not photogrammetry.** A phone photo set gives a good
  turntable; a true GLB needs supplier files or a scan.
- **One local 585M model will not out-strategise a human marketer.** It will
  out-*execute* one: faster drafts, consistent media, no forgotten alt text,
  no missed restock, every action logged.
- **The win is operational leverage**, not magic: one person running a store
  like a team of five, with a paper trail for every change.
