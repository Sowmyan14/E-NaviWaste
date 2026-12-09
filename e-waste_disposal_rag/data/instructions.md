# Checking data records against their source pages

Every device needs some handling before it is recycled: backing up and wiping, signing out of accounts, removing
cards, dealing with batteries, ink or refrigerant, and so on. Each YAML file in `data/` makes claims about that
handling, and each claim points at a web page. This file says how to check a record against its page and then
mark it reviewed. The table at the bottom lists, for each YAML file, what to look for on the page.

ONLY carry out verfication if the page has not been verified. Launch a different subagent for every YAML file and one subagent should not handle more than 10 URLs. Launch a new subagent in the same YAML file once the previous one has handled 10 URLS, don't carry over this agent to a new file even if it has not reached its 10 URL capacity.

## General procedure

1. **Pick the records to check.** Check only records whose `review` is `null`, or is not a
   `{reviewer, reviewed_on, hash}` mapping. A plain string such as `review: "2026-12-1"` does not count as a
   review: `review show` reports it as `not reviewed`.

2. **Find the page.**
   - If the record has a `url`, use it (only in `maker_links.yaml`).
   - If the record has a `source_id` (passages) or `source_ids` (profile items), look the ID up in `sources.yaml`
     and use that entry's `url`. A profile can cite several sources; load each of them.
   - If the record has no URL and no source ID, there is nothing to load. Follow that file's row in the table.

3. **Load the page in headless Chrome.** Use a throwaway environment, not the project venv.
   - Use the installed Chrome (`channel="chrome"`), `playwright-stealth`,
     `--disable-blink-features=AutomationControlled`, a normal desktop user agent, `locale=en-US`, and a
     1366×900 viewport. Load pages one at a time.
   - Wait for `networkidle`, then a few seconds more.
   - Read the hidden text as well as the visible text. Many support sites (Samsung, Google, HP, Xbox) keep their
     steps in collapsed sections. Use `textContent` on `<main>`, or click "Expand all" when the content only
     loads when a section is opened.
   - Treat the page as **blocked** if it shows a CAPTCHA, "access denied" or "unusual traffic", or has fewer
     than about 400 characters of text. Also treat it as blocked if it redirects to an unrelated page.
   - For a PDF source (`nist_800_88`, `cpsc_fridge`), download the file and read its text.

4. **Decide.** A person or agent reads the page text; a keyword match alone is not enough. "Cloud" or
   "backup" in the site's menu does not count.
   - **Pass:** the page has steps or clear guidance for **at least one** of the things listed for that file in
     the table.
   - **Pass with a note:** if any listed thing is missing, approve anyway and add
     `note: "missing <thing>"` inside the `review` mapping. List several in one string, separated by
     commas, for example `note: "missing backup, missing sign-out"`.
   - **Fail:** if none of the listed things is on the page, or the page is about something else, leave
     `review: null` and report it.
   - **Blocked:** leave `review: null` and report it.

5. **Approve passing records.** Run from `e-waste_disposal_rag/` with the project venv:

   ```bash
   ../.venv.nosync/bin/python -m ewaste_rag review approve RECORD_ID --reviewer "ahanapraveen1-claude"
   ```

   - `approve` refuses when the reviewer is the same person as the `author`.
   - Do not edit any field outside `review`. The hash covers every other field, so any other edit hides the
     record again.

6. **Add notes, if any.** Insert `, note: "..."` before the closing `}` of the new `review:` line. The hash does
   not cover `review`, so the note does not break the approval.

7. **Verify and rebuild.**

   ```bash
   ../.venv.nosync/bin/python -m ewaste_rag review show RECORD_ID   # status must be "ok"
   ../.venv.nosync/bin/python -m ewaste_rag build
   ```

8. **Report** in a table with these columns: record ID, verdict, the matching text found, notes. Also list:
   - records left null, and why;
   - borderline calls, such as a single sentence counted as guidance, or steps that are only on a linked page.

## What to look for, per file

| YAML file | What the loaded page should contain |
|---|---|
| `maker_links.yaml` | The record's `url` is the maker's own page for that brand and category. It should have one or both of:<br>• **backup**: how to save, transfer, sync or export the user's data or settings first;<br>• **reset**: how to factory reset, erase or wipe the device.<br>Note `missing backup` or `missing reset`. Devices with little data, such as routers and printers, still count, because they store Wi-Fi details, accounts and logs. |
| `sources.yaml` | This file has no `review` field and `approve` does not apply to it. Check that each `url` loads and is published by the organisation in `title`, and that its content suits `use`:<br>• `index`: guidance that can be paraphrased;<br>• `referral`: a locator or programme that a user can be sent to;<br>• `link_only`: a maker page for the device named.<br>Update `last_checked` to today's date for each page you read. Report dead or redirected URLs; do not change them. |
| `passages/passage.epa_battery.damaged.yaml` | `epa_battery` page: a swollen lithium-ion battery is damaged and a fire hazard; contact the maker, retailer, state waste agency or household hazardous waste (HHW) programme; store it safely away from flammable materials; call 911 if a fire is imminent; never put it in the trash or curbside recycling. |
| `passages/passage.epa_battery.disposal.yaml` | `epa_battery` page: keep batteries out of the trash and curbside recycling because of fire risk; take them to battery recycling or HHW; what the chasing-arrows symbol means; tape the terminals or bag each battery; avoid extreme heat and cold. |
| `passages/passage.epa_recyclers.certified.yaml` | `epa_recyclers` page: use certified recyclers; the R2 and e-Stewards standards; what they cover (environment, worker safety, data security, downstream handlers, data destruction); ongoing oversight; locator pages. |
| `passages/passage.ftc_phone.steps.yaml` | `ftc_phone` page: back up; remove or destroy the SIM; remove the memory card; factory reset and what it clears; update 2FA phone numbers and authenticator apps; recycle through the maker, carrier, a store or EPA guidance. |
| `passages/passage.ncsc_second_hand.limits.yaml` | `ncsc_second_hand` page: a factory reset has limits; experts may recover data; points to the NCSC secure sanitisation guidance. |
| `passages/passage.ncsc_second_hand.prepare.yaml` | `ncsc_second_hand` page: keep a copy of your data; list your accounts; move smart-home control elsewhere; check that SMS codes work on another device; use the built-in erase and what it removes; do not keep personal files when giving the device away; other devices (TVs, trackers, speakers, consoles) need resetting too. |
| `passages/passage.ncsc_smart.reset.yaml` | `ncsc_smart` page: factory reset smart home devices before selling or giving them away; the reset removes personal data; the maker's site explains how; reset if someone else has taken control; unlink from apps and accounts and remove recordings. |
| `passages/_template.yaml` | Skip. This is a template and is never reviewed. |
| `profiles/_common.yaml` | For each item, its sources should show:<br>• `common-backup`: back up data (`ftc_phone`, `ncsc_second_hand`);<br>• `common-sign-out`: note accounts and sign out (`ncsc_second_hand`);<br>• `common-remove-cards`: remove cards (`ftc_phone`);<br>• `common-battery`: check for a swollen or damaged battery (`epa_battery`).<br>Note `missing <item-id>` for each item whose source does not support it. |
| `profiles/_general.yaml` | • `general-backup`: back up (`ftc_phone`, `ncsc_second_hand`);<br>• `general-accounts`: sign out of accounts or remove the device from them (`ncsc_second_hand`);<br>• `general-sim-cards`: remove SIM and memory cards (`ftc_phone`);<br>• `general-erase`: erase using the maker's instructions (`ncsc_second_hand`);<br>• `general-battery` and `general-no-trash`: battery checks; no trash or curbside recycling (`epa_battery`). |
| `profiles/appliance.yaml` | • `appliance-reset`: factory reset connected devices (`ncsc_smart`);<br>• `appliance-unplug`: unplug and empty it;<br>• `appliance-no-disassembly`: do not take it apart (both `whirlpool_recycling`);<br>• `appliance-take-back`: retailer take-back or an appliance recycler (`epa_rad`).<br>`appliance-account` has no source, so the build drops it. Note `missing source appliance-account`. |
| `profiles/bare_storage.yaml` | `bare_storage-intact` (hand it to a sanitization service intact) has no source and is dropped, which leaves the profile with no items. Leave it null and report it. A suitable source would be `ncsc_storage` or `nist_800_88`. |
| `profiles/computer.yaml` | • `computer-encryption`: make sure the disk is encrypted (`cisa_old_devices`);<br>• `computer-deauthorize`: deauthorize or unlink services (`vendor_microsoft`);<br>• `computer-save-files`: save files to a cloud or external drive, important ones first (`ftc_computer`, `vendor_microsoft`);<br>• `computer-reset`: reset steps (`vendor_microsoft`, `apple_mac_erase`).<br>Skip `computer-remove-usb` (`basis: design`). |
| `profiles/cooling_appliance.yaml` | • `cooling_appliance-reset`: factory reset connected devices (`ncsc_smart`);<br>• `cooling_appliance-refrigerant`: do not remove refrigerant yourself (`epa_refrigerant`);<br>• `cooling_appliance-door`: take the door off a fridge or freezer (`cpsc_fridge`, a PDF);<br>• `cooling_appliance-recycler`: a recycler that recovers refrigerant (`epa_rad`, `epa_refrigerant`).<br>`cooling_appliance-account` has no source. Note `missing source cooling_appliance-account`. |
| `profiles/ereader.yaml` | • `ereader-deregister`: deregister from the account (`amazon_kindle_deregister`);<br>• `ereader-reset`: factory reset steps (`amazon_ereader_reset`);<br>• `ereader-battery`: battery guidance before disposal (`epa_electronics`).<br>Skip `ereader-cards` (design). |
| `profiles/game_console.yaml` | • `game_console-deactivate`: deactivate the console or remove it from the account (`vendor_microsoft`, `playstation_deactivate`);<br>• `game_console-storage`: remove storage cards (`cybersafe_console`, `nintendo_disposal`);<br>• `game_console-reset`: reset steps (`vendor_playstation`, `vendor_nintendo`, `vendor_xbox`).<br>Skip `game_console-non-electronic` (design). |
| `profiles/home_printer.yaml` | • `home_printer-network`: restore defaults and clear network settings or history (`vendor_hp`);<br>• `home_printer-recycling`: free recycling service (`hp_recycling`);<br>• `home_printer-storage`: printer storage and wiping it (`ftc_copier`);<br>• `home_printer-ink`: remove and package ink or toner (`hp_printer_disposal`, `hp_printer_disposal_in`).<br>Skip the design items. |
| `profiles/phone_tablet.yaml` | • `phone_tablet-find-lock`: turn off Find My or Activation Lock;<br>• `phone_tablet-esim`: transfer or cancel the eSIM;<br>• `phone_tablet-unpair-watch`: unpair watches (these three from `apple_iphone_sell`);<br>• `phone_tablet-remove-sim`: remove the SIM and memory card (`ftc_phone`);<br>• `phone_tablet-erase`: erase steps (`apple_iphone_sell`, `vendor_google`, `vendor_samsung`). |
| `profiles/router.yaml` | • `router-reset`: factory reset clears network settings (`vendor_netgear`).<br>`router-cloud` has no source. Note `missing source router-cloud`. |
| `profiles/smartwatch.yaml` | • `smartwatch-unpair`: unpair from the phone (`apple_watch_sell`, `samsung_watch_reset`);<br>• `smartwatch-account`: confirm it left the account (`apple_device_list`);<br>• `smartwatch-plan`: end the cellular plan (`apple_watch_sell`, `google_watch_reset`);<br>• `smartwatch-wipe`: factory reset (all three watch sources).<br>Skip `smartwatch-bands` (design). |
| `profiles/tv_streaming.yaml` | • `tv_streaming-app`: remove it from the companion app (`google_cast_reset`, `vendor_roku`);<br>• `tv_streaming-apps`: sign out of apps or accounts (`samsung_tv_signout`);<br>• `tv_streaming-reset`: reset steps (`vendor_roku`, `samsung_tv_reset`, `google_cast_reset`, `vendor_amazon`).<br>Skip `tv_streaming-wires` (design). |
| `categories.yaml` | There is no page to load. Do not approve automatically. A person checks that each synonym really names a device in that category and doesn't overlap with another category. Report the records as needing a person. |
| `scenarios.yaml` | There is no page to load. Each scenario's `go_to_text` is a referral rule tied to `handled_by` in `rules.py`, not a sourced claim. Do not approve automatically. A person checks that `go_to_text` matches the rule. Report the records as needing a person. |
