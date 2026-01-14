# Fournasier 1

**Date:** 2025-11-11

## Attendees
- Massimo Fournasier
- Jakob
- Full Team

## Meeting Type
- [ ] Supervisor Weekly
- [x] Fournasier Monthly
- [ ] Internal
- [ ] Irregular

## Brief Summary
**one-liner:** Presentation of our current progress and where we want to go.

---
- Fournasier presented introduced himself as a "friendly" face
- Presentation Flow: went smoothly after an initial interruption:
  - One-Shot Models:
    - Fournasier suggested using one-shot models early in the problem statement (he probably assumed we wanted to create a SR model).
    - We clarified our problem statement and proposed comparing the uncertainty of our data-driven models and one-shot algorithms.
    - Jakob noted this comparison might be difficult or meaningless, as the Sentinel-2 SR paper showed one-shot models performing similarly well on some metrics already.
    - Presentation continued, no final statement from Fournasier like "do it" or "don't do it".


- Fournasier's Feedback:
  - Project: "good plan", "fine preliminary work", content and scope are okay.
  - Presentation: "presentation is good".
  - Team Process: Suggested meeting in person; was satisfied when told the team already meets 3h/week.
  - Analysis: Asked about theoretical bounds and mathematical analysis of the models.
  - Next Steps: Strongly suggested creating an "empirical analysis" using the ground truth and SR data. He wants to see an error "distribution" (e.g., a "heatmap") that shows where errors occur and how large they are, extending beyond just mean/std. **I couldn't follow 100%, this is my best interpretation - Timo**
- Team Remark: Jakob and the team noted that the Sentinel-2 SR paper achieved a similar heatmap by repeating inference many times, and Jakob expects an analytical analysis would produce a similar result.

---
**Fournasier left the meeting**

Internal Discussion (Team & Jakob)
- On Fournasier's Style: 
  - Jakob's opinion is that Fournasier is fine with "smaller problems" and isn't just focused on a single "huge problem."

- On Original Project Idea (Distribution Shift):
  - Jakob's original idea: "train the model in a controlled setup, then introduce a distribution shift and see how it behaves."
  - This didn't initially include color changes, blur, or cloud augmentation. Which would work without retraining or finetuning.
  - If using Stefan's model, we should continue training it on more data (not just the subset) and possibly add noise to the forward operator.
  - Other possible shifts: Images from other countries. Jakob will ask colleagues for data. The goal would be to detect this shift (e.g., in latent space). Even 20 non-US images would be a fine start. (Risk: they may just be detected as OOD due to different sensors).

- On Fournasier's One-Shot Suggestion:
    - Plan: Jakob suggests (at maximum) finding simple methods (bilinear, edge sharpening) and showing how their error distributions compare and how sensitive they are to shifts, possibly as a side note.
    - Brainstorm: Could one-shot methods (which are constant and unaffected by distribution shift) be used as a proxy? If the data-driven method's results diverge from the one-shot method's results, the data-driven one is "possibly wrong."


**Attached Documents:**
- [Presentation Slides (PDF)](docs/Milestone_11_11.pdf)
- [Meeting Notes, Raw - TImo (TXT)](docs/fournasier-1-meeting-notes-raw-timo.txt)

## Discussion Points

- Fournasier
    - Use of one-shot models 
    - Empirical error distribution analysis/heatmaps 
    - Comparison of analytical error analysis vs. repeated inference (Jakob's reply)
- Jakob & Team
    - Revisiting the original "distribution shift" project idea
      - via color changes, blur, cloud overlays, new images
        - Sourcing non-US (international) data for distribution shift testing
      - via finetuning with one semantic class left out
    - Augmenting training (e.g., noise, blur) if using Stefan's model
    - Using simple one-shot methods (e.g., bilinear) as a baseline comparison
    - Brainstorm: Using one-shot methods as a "proxy" to detect data-driven model failures


## Next Steps
- Rework the experiment proposals until Wednesday to get written feedback from Jakob on Thursday

## Notes

