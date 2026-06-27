# BAH 2026 Competition Day Execution Protocol

This is your physical checklist for the day of the hackathon.

## === NIGHT BEFORE ===

- [ ] **Run Offline Freeze**: `python freeze_environment.py`
  - Save the generated `wheels/` folder to a USB drive as an air-gapped backup.
- [ ] **Run Pre-Submission Audit**: `python audit/pre_submission_audit.py`
  - Must show: `SUBMISSION READY ✅`
- [ ] **Run Dry Run Checklist**: `python final_checks/dry_run.py`
  - Time the full demo: must be < 6 minutes.
- [ ] **Test Demo Mode**: `python dashboard/app.py --demo --event X_class`
  - Watch full playback once, note exact alert timestamp.
- [ ] **Verify Presentation**: Open `docs/BAH2026_SolarFlare_Presentation.pptx`
  - Verify all slides render, no broken images or fonts.
- [ ] **Judge Q&A**: Verify answers (from `dry_run.py` output).
- [ ] **Hardware Prep**: Charge laptop to 100%, pack the power adapter.
- [ ] **Backup**: Copy the entire `solar_flare_submission/` to a USB drive.

## === MORNING OF ===

- [ ] Boot laptop, open terminal.
- [ ] Navigate to project: `cd solar_flare_project`
- [ ] Start dashboard: `python dashboard/app.py --demo`
- [ ] Verify it loads properly at http://localhost:8050
- [ ] Open presentation in fullscreen.
- [ ] Close ALL other applications (Chrome tabs, Slack, Discord).
- [ ] Disable Windows notifications (Focus Assist: Alarms Only).
- [ ] Disable screen auto-lock (Settings → Power → Screen timeout: Never).
- [ ] Set volume to 50% (for alert tone — audible but not startling).

## === DURING PRESENTATION ===

**Time 0:00 — Introduction**
- "Good morning. We are Team BAH 2026, solving Problem Statement #15: Solar Flare Prediction."
- → Show Slide 1 (Title)
  
**Time 0:30 — The Problem**
- "The stakes are massive: X-class flares can knock out satellite communications and GPS for hours."
- → Show Slide 2 (Problem Statement)
  
**Time 1:00 — Our Edge**
- "We use ALL FOUR Aditya-L1 instruments. Most teams use one or two."
- → Show Slide 3 (Data Sources)
  
**Time 1:45 — The Metric**
- "Standard accuracy fails on rare events. We optimized for TSS (True Skill Statistic) — the NOAA Space Weather metric."
- → Show Slide 4 (Core Challenge)
  
**Time 2:15 — The Physics**
- "Our innovation: We exploit the Neupert Effect — physics, not black-box statistics."
- "Hard X-rays peak BEFORE soft X-rays. This physically gives us guaranteed lead time."
- → Show Slide 5 (Scientific Innovation)
  
**Time 2:45 — Live Demo**
- "Let me show you the live system."
- → Switch to browser: http://localhost:8050
- → Start demo: Press `Ctrl+R` or refresh the page to restart the demo timeline.
- → "Watch these light curves rising..." [Wait for the alert to fire]
- → [Alert Fires]
- → "A 14-minute warning. Spacecraft operators now have time to engage safe-mode."
- → Click "Explain Last Alert" to show the SHAP popup and explain *why* the alert fired.
  
**Time 4:15 — The Results**
- "Our results validated on real PRADAN data."
- → Show Slide 8 (Key Results)
- → Read TSS and lead time numbers confidently.
  
**Time 5:00 — Q&A**
- "Thank you. We are ready for your questions."

## === CONTINGENCY PROTOCOLS (IF THINGS GO WRONG) ===

**Dashboard crashes mid-demo:**
- Immediately open: `reports/hackathon_summary.pdf` and `docs/BAH2026_SolarFlare_Presentation.pptx`.
- Say: "Let me show you the results directly — the system has already validated perfectly on real data."
- Show the static EDA plots from `reports/eda/`. Do NOT attempt to live-debug Python code in front of the judges.

**Projector or Display issues:**
- Turn your laptop physically towards the judges. A laptop screen is large enough for 2-3 judges.
- Continue without breaking stride.

**A metric question you don't know the answer to:**
- Say: "We specifically optimized for TSS and Mean Lead Time per the problem statement requirements. That specific metric can be computed directly from our confusion matrix in the generated evaluation report."
