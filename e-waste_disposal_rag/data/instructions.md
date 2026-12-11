# Checking data records against their source pages

Every device needs some handling before it is recycled: backing up and wiping, signing out of accounts, removing
cards, dealing with batteries, ink or refrigerant, and so on. Each YAML file in `data/` makes claims about that
handling, and each claim points at a web page. This file says how to check a record against its page and then
mark it reviewed. The table at the bottom lists, for each YAML file, what to look for on the page.

ONLY carry out verification if the page has not been verified. Launch a different subagent for every YAML file and one subagent should not handle more than 10 URLs. Launch a new subagent in the same YAML file once the previous one has handled 10 URLS, don't carry over this agent to a new file even if it has not reached its 10 URL capacity.

## General procedure

1. **Pick the records to check.** Check only records whose `review` is `null`, or is not a
   `{reviewer, reviewed_on, hash}` mapping. A plain string such as `review: "2026-12-1"` does not count as a
   review: `review show` reports it as `not reviewed`.

2. **Find the page.**
   - If the record has a `url`, use it (only in `maker_links.yaml`).
   - For a passage, look up its `source_id` in `sources.yaml` and use that entry's `url`.
   - For a profile, find the sources using the values under each item's `source_ids`. Each value corresponds to
     one source in `sources.yaml`, the entry with the same `source_id`; use that entry's `url`. For example,
     `source_ids: ["ftc_phone"]` means the `url` of the `ftc_phone` entry. An item can list several sources;
     load each of them.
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
   - **Fail (passages only):** also compare each statement in the passage's `text` with the page. If the page
     contradicts or does not support any statement, leave `review` as it is and report that statement, even if
     the page covers the listed things. Paraphrasing is fine. Do not edit `text` yourself.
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

| YAML file | What to look for on the page |
|---|---|
| `maker_links.yaml` | The record's `url` is the maker's own page for that brand and category. It should have one or both of:<br>• **backup**: how to save, transfer, sync or export the user's data or settings first;<br>• **reset**: how to factory reset, erase or wipe the device.<br>Note `missing backup` or `missing reset`. Devices with little data, such as routers and printers, still count, because they store Wi-Fi details, accounts and logs. |
| `sources.yaml` | This file has no `review` field and `approve` does not apply to it. Check that each `url` loads and is published by the organisation in `title`, and that its content suits `use`:<br>• `index`: guidance that can be paraphrased;<br>• `referral`: a locator or programme that a user can be sent to;<br>• `link_only`: a maker page for the device named.<br>Update `last_checked` to today's date for each page you read. Report dead or redirected URLs; do not change them. |
| `passages/passage.epa_battery.damaged.yaml` | On the `epa_battery` page, look for instructions on:<br>• **identification**: how to recognise a damaged battery;<br>• **safe handling**: what to do with it until disposal, and in an emergency;<br>• **disposal**: how to dispose of it properly, including who to contact and where it must not go. |
| `passages/passage.epa_battery.disposal.yaml` | On the `epa_battery` page, look for instructions on:<br>• **where to take it**: which places accept used lithium-ion batteries, and which bins to avoid and why;<br>• **labels**: how to interpret recycling symbols on a battery;<br>• **preparation**: how to store, package and transport batteries safely before drop-off. |
| `passages/passage.epa_recyclers.certified.yaml` | On the `epa_recyclers` page, look for guidance on:<br>• **certification**: which recycler certifications are recognised and how recyclers earn and keep them;<br>• **coverage**: what the certifications require, including how data on devices is protected;<br>• **finding one**: how to locate a certified recycler. |
| `passages/passage.ftc_phone.steps.yaml` | On the `ftc_phone` page, look for instructions on:<br>• **backup**: how to save data before getting rid of a phone;<br>• **cards**: what to do with the SIM and memory cards;<br>• **erase**: how to remove personal data from the phone;<br>• **accounts**: how to keep access to accounts that use the phone or its number for verification;<br>• **disposal**: where to recycle the phone. |
| `passages/passage.ncsc_second_hand.limits.yaml` | On the `ncsc_second_hand` page, look for guidance on:<br>• **reset limits**: whether data can still be recovered after a factory reset;<br>• **stronger option**: what to do when data must not be recoverable. |
| `passages/passage.ncsc_second_hand.prepare.yaml` | On the `ncsc_second_hand` page, look for instructions on:<br>• **backup**: how to save personal data first;<br>• **accounts**: how to avoid losing access to accounts, sign-in codes or smart-home devices that depend on the device;<br>• **erase**: how to erase the device, and which reset options to choose or avoid;<br>• **other devices**: whether devices other than phones need the same treatment. |
| `passages/passage.ncsc_smart.reset.yaml` | On the `ncsc_smart` page, look for instructions on:<br>• **reset before disposal**: whether and why to reset a smart device before selling or giving it away;<br>• **how to reset**: where to find the steps for a particular device;<br>• **compromised device**: what to do if someone else may control it;<br>• **accounts**: how to unlink it from apps and accounts. |
| `passages/_template.yaml` | Skip. This is a template and is never reviewed. |
| `profiles/_common.yaml` | For each item, look in its sources for:<br>• `common-backup`: instructions for saving data before disposal (`ftc_phone`, `ncsc_second_hand`);<br>• `common-sign-out`: instructions for identifying and signing out of linked accounts (`ncsc_second_hand`);<br>• `common-remove-cards`: instructions for removing SIM or memory cards (`ftc_phone`);<br>• `common-battery`: instructions for identifying and handling a swollen or damaged battery (`epa_battery`).<br>Note `missing <item-id>` for each item whose source does not support it. |
| `profiles/_general.yaml` | For each item, look in its sources for:<br>• `general-backup`: instructions for saving data before disposal (`ftc_phone`, `ncsc_second_hand`);<br>• `general-accounts`: instructions for signing out of accounts or removing the device from them (`ncsc_second_hand`);<br>• `general-sim-cards`: instructions for removing SIM and memory cards (`ftc_phone`);<br>• `general-erase`: instructions for erasing personal data, or directions to the maker's steps (`ncsc_second_hand`);<br>• `general-battery`: instructions for identifying and handling a swollen or damaged battery (`epa_battery`);<br>• `general-no-trash`: rules on which bins lithium batteries and their devices must stay out of (`epa_battery`);<br>• `general-recycler`: guidance on choosing a certified recycler (`epa_recyclers`).<br>Skip `general-sanitization` (design). |
| `profiles/appliance.yaml` | For each item, look in its sources for:<br>• `appliance-reset`: instructions for resetting connected devices before disposal (`ncsc_smart`);<br>• `appliance-unplug`: instructions for preparing the appliance for pickup or recycling (`whirlpool_recycling`);<br>• `appliance-no-disassembly`: guidance on whether owners should take it apart (`whirlpool_recycling`);<br>• `appliance-take-back`: options for take-back or recycling (`epa_rad`).<br>`appliance-account` has no source, so the build drops it. Note `missing source appliance-account`. |
| `profiles/bare_storage.yaml` | `bare_storage-intact` (hand it to a sanitization service intact) has no source and is dropped, which leaves the profile with no items. Leave it null and report it. A suitable source would be `ncsc_storage` or `nist_800_88`. |
| `profiles/computer.yaml` | For each item, look in its sources for:<br>• `computer-encryption`: guidance on encrypting the disk before disposal (`cisa_old_devices`);<br>• `computer-deauthorize`: instructions for deauthorizing or unlinking services and accounts (`vendor_microsoft`);<br>• `computer-save-files`: instructions for choosing and saving files to keep (`ftc_computer`, `vendor_microsoft`);<br>• `computer-reset`: steps for erasing or resetting the computer (`vendor_microsoft`, `apple_mac_erase`).<br>Skip `computer-remove-usb` (`basis: design`). |
| `profiles/cooling_appliance.yaml` | For each item, look in its sources for:<br>• `cooling_appliance-reset`: instructions for resetting connected devices before disposal (`ncsc_smart`);<br>• `cooling_appliance-refrigerant`: rules on who may remove refrigerant and how (`epa_refrigerant`);<br>• `cooling_appliance-door`: instructions for making a discarded fridge or freezer safe for children (`cpsc_fridge`, a PDF);<br>• `cooling_appliance-recycler`: guidance on finding a recycler that handles refrigerant properly (`epa_rad`, `epa_refrigerant`).<br>`cooling_appliance-account` has no source. Note `missing source cooling_appliance-account`. |
| `profiles/ereader.yaml` | For each item, look in its sources for:<br>• `ereader-deregister`: steps for deregistering the device from its account (`amazon_kindle_deregister`);<br>• `ereader-reset`: steps for factory resetting it (`amazon_ereader_reset`);<br>• `ereader-battery`: instructions for checking or handling the battery before disposal (`epa_electronics`).<br>Skip `ereader-cards` (design). |
| `profiles/game_console.yaml` | For each item, look in its sources for:<br>• `game_console-deactivate`: steps for deactivating the console or removing it from an account (`vendor_microsoft`, `playstation_deactivate`);<br>• `game_console-storage`: instructions for removing storage cards or drives (`cybersafe_console`, `nintendo_disposal`);<br>• `game_console-reset`: steps for factory resetting it (`vendor_playstation`, `vendor_nintendo`, `vendor_xbox`).<br>Skip `game_console-non-electronic` (design). |
| `profiles/home_printer.yaml` | For each item, look in its sources for:<br>• `home_printer-network`: steps for clearing network settings, history or other saved data (`vendor_hp`);<br>• `home_printer-recycling`: whether the maker offers recycling, what it costs and how to use it (`hp_recycling`);<br>• `home_printer-storage`: instructions for finding out whether the machine stores data and wiping it (`ftc_copier`);<br>• `home_printer-ink`: instructions for removing and packaging ink or toner (`hp_printer_disposal`, `hp_printer_disposal_in`).<br>Skip the design items. |
| `profiles/phone_tablet.yaml` | For each item, look in its sources for:<br>• `phone_tablet-find-lock`: steps for turning off Find My or Activation Lock (`apple_iphone_sell`);<br>• `phone_tablet-esim`: steps for transferring or cancelling an eSIM (`apple_iphone_sell`);<br>• `phone_tablet-unpair-watch`: steps for unpairing a watch (`apple_iphone_sell`);<br>• `phone_tablet-remove-sim`: instructions for removing the SIM and memory card (`ftc_phone`);<br>• `phone_tablet-erase`: steps for erasing the device (`apple_iphone_sell`, `vendor_google`, `vendor_samsung`). |
| `profiles/router.yaml` | For each item, look in its sources for:<br>• `router-reset`: steps for factory resetting the router, and what the reset clears (`vendor_netgear`).<br>`router-cloud` has no source. Note `missing source router-cloud`. |
| `profiles/smartwatch.yaml` | For each item, look in its sources for:<br>• `smartwatch-unpair`: steps for unpairing the watch from the phone (`apple_watch_sell`, `samsung_watch_reset`);<br>• `smartwatch-account`: how to check which devices are on the account and remove one (`apple_device_list`);<br>• `smartwatch-plan`: instructions for ending or keeping the cellular plan (`apple_watch_sell`, `google_watch_reset`);<br>• `smartwatch-wipe`: steps for erasing the watch (`apple_watch_sell`, `google_watch_reset`, `samsung_watch_reset`).<br>Skip `smartwatch-bands` (design). |
| `profiles/tv_streaming.yaml` | For each item, look in its sources for:<br>• `tv_streaming-app`: steps for removing the device from its companion app (`google_cast_reset`, `vendor_roku`);<br>• `tv_streaming-apps`: steps for signing out of apps or accounts (`samsung_tv_signout`);<br>• `tv_streaming-reset`: steps for factory resetting it (`vendor_roku`, `samsung_tv_reset`, `google_cast_reset`, `vendor_amazon`).<br>Skip `tv_streaming-wires` (design). |
| `categories.yaml` | There is no page to load. Do not approve automatically. A person checks that each synonym really names a device in that category and doesn't overlap with another category. Report the records as needing a person. |
| `scenarios.yaml` | There is no page to load. Each scenario's `go_to_text` is a referral rule tied to `handled_by` in `rules.py`, not a sourced claim. Do not approve automatically. A person checks that `go_to_text` matches the rule. Report the records as needing a person. |
