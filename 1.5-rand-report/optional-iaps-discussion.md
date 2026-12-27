# Optional Day 1 supplement — RAND and IAPS

This optional supplement retains the broader multi-report discussion that
previously accompanied the RAND section. It is not part of the Day 1 core route.

This 85-minute discussion session guides you through two reports on AI infrastructure security. You'll work through specific sections of each document to understand threat frameworks, security implementations, and defensive approaches.

## Required Reading Materials

**Before the session, ensure you have access to:**

1. **RAND Corporation Report**: "Securing AI Model Weights" (RRA2849-1)
   - **Link**: https://www.rand.org/content/dam/rand/pubs/research_reports/RRA2800/RRA2849-1/RAND_RRA2849-1.pdf
   - **Alternative**: Search for "RAND RRA2849-1 AI model weights security"

2. **IAPS Research**: "Accelerating AI Data Center Security"
   - **Link**: https://www.iaps.ai/research/accelerating-ai-data-center-security
   - **Full report (PDF)**: https://www.iaps.ai/s/Accelerating-AI-Data-Center-Security.pdf (the page above has only the executive summary)

### Quick Reference Guide

**Key Sections for Exercises** (page numbers as printed in the reports):

**RAND Report:**
- Operational Capacity Levels (OC1-OC5): Chapter 4, pp. 9-10
- Security Level Framework (SL1-SL5): Chapter 6, pp. 21-33
- Protected Environments: list on p. 23
- Attack Vector Examples: Appendix A, pp. 37-69

**IAPS Research:**
- Three attack techniques: "How Adversaries Could Attack AI Data Centers", pp. 17-19
- Four recommendations: "Policy Recommendations for Accelerating AI Data Center Security", pp. 20-28
- Side-Channel Attacks: p. 18
- Supply Chain Vulnerabilities: p. 19

---

## Discussion Structure

### Part 1: RAND Framework - Understanding the Threat Landscape (40 minutes)

#### Optional Exercise 1.5.S1: Operational Capacity Classification

> **Difficulty**: 2/5
> **Importance**: 5/5

**Task**: Open the RAND report and locate the Operational Capacity (OC) classifications section.

**Questions for Group Discussion:**
1. According to RAND, what distinguishes OC4 from OC5 threat actors?
2. Which OC level can realistically compromise GPU firmware supply chains?
3. How does RAND estimate the cost difference between OC2 and OC5 operations?

<details>
<summary><b>Answers</b></summary>

1. OC4: about 100 people, one year, up to $10 million; the top nations can run more than 100 such operations a year. OC5: about 1,000 people who are years ahead of the public state of the art, several years, up to $1 billion, for a handful of top priorities (p. 10).
2. OC3 and up, by the closest rows of Table 5.2. RAND has no row for GPU firmware, but two supply chain rows include GPUs (pp. 53, 64): "Intentional ML supply chain compromise" and "Services and equipment the organization uses". Both score 1, 2, 4, 5, 5 for OC1 to OC5 (p. 16).
3. By budget: up to $10,000 against up to $1 billion, 100,000 times as much (p. 10).

</details>

**Group Exercise**: Use Figure 4.1 (p. 10) and Table 5.2 (pp. 15-17) to classify each scenario. Give the lowest OC level that is likely to succeed (a score of 4 or 5):

- **Scenario A**: Social engineering attack against ML researchers to steal cloud credentials
- **Scenario B**: Custom hardware implant placed during chip manufacturing  
- **Scenario C**: Insider threat using legitimate access to copy model checkpoints
- **Scenario D**: Advanced persistent threat with multiple zero-day exploits

<details>
<summary><b>Answer Key (RAND Classifications)</b></summary>

Scores are for OC1 to OC5, from Table 5.2.

- **Scenario A**: **OC2** - "Social engineering" scores 3, 4, 5, 5, 5 (p. 15)
- **Scenario B**: **OC3** - "Services and equipment the organization uses" scores 1, 2, 4, 5, 5 (p. 16). This row covers everything from GPUs to printers (p. 64). RAND has no separate score for an implant made at the chip factory, so OC4 or OC5 is a fair answer if you say why
- **Scenario C**: **OC3** - By definition: insiders belong to OC3, while OC1 and OC2 start without access to the organization (p. 10)
- **Scenario D**: **OC4** - "Direct access to zero-days at scale" scores 1, 1, 2, 4, 5. "Finding and exploiting individual zero-days" already scores 4 at OC3 (p. 15)

**Key RAND Insight**: Supply chain attacks don't need a nation-state. Through equipment and services, or through third-party code, they already score 4 out of 5 for OC3 (Table 5.2, p. 16).

</details>

#### Optional Exercise 1.5.S2: Security Level Mapping

> **Difficulty**: 3/5
> **Importance**: 4/5

**Task**: Find the Security Level (SL1-SL5) framework in the RAND report.

**Analysis Questions:**
1. What are the five environments that RAND identifies?
2. Does RAND say at what model capability SL4 becomes necessary? What should the choice depend on (p. vi)?
3. Which security level asks for protection equivalent to that required for Top Secret information?

<details>
<summary><b>Answers</b></summary>

1. Model training, research, internal deployment, public API and on-premises deployment (p. 23).
2. No. The choice depends on what the model can do, whether that threatens national security or competitiveness, and whether others already offer the same (p. vi).
3. SL5 (Table 6.5, p. 31).

</details>

**Mapping Exercise**: Based on the RAND framework, assign appropriate security levels:

| Environment | Current Practice | Your SL | Justification |
|-------------|-----------------|------------------------|---------------|
| Research Lab (Pre-training) | Standard enterprise security | ? | ? |
| Production Training (Frontier Model) | Enhanced cloud security | ? | ? |
| Public API Deployment | SOC 2 compliance | ? | ? |
| Internal Model Testing | Basic access controls | ? | ? |
| On-Premises Inference | Hardware security modules | ? | ? |

<details>
<summary><b>Example Answer (ours: RAND assigns no levels to environments)</b></summary>

| Environment | Example SL | Why |
|-------------|------------------------|---------------------------|
| Research Lab (Pre-training) | **SL2-SL3** | Pre-publication research requires enhanced protection but not maximum security |
| Production Training (Frontier Model) | **SL4-SL5** | Highest value target |
| Public API Deployment | **SL3** | Deployed models need high protection but operational considerations limit SL4+ |
| Internal Model Testing | **SL3** | Internal deployment with controlled access to model capabilities |
| On-Premises Inference | **SL2-SL3** | Depends on model capability and deployment context |

Different levels only make sense for different models: a second, less secure copy of the same weights is enough to lose them (p. 33).

**RAND Key Quote**: "Achieving SL5 is currently not possible. Realizing all SL5 measures will likely require assistance from the national security community." (p. 32)

</details>

---

### Part 2: IAPS Data Center Security - Critical Attack Vectors (35 minutes)

#### Optional Exercise 1.5.S3: Attack Vector Prioritization

> **Difficulty**: 2/5
> **Importance**: 5/5

**Task**: Read "How Adversaries Could Attack AI Data Centers" (pp. 17-19) in the IAPS report.

**Reading Assignment**: Each group takes one threat area and presents to others:
- **Group A**: Side-Channel Attacks
- **Group B**: Hardware Supply Chain Vulnerabilities  
- **Group C**: Model Weight Exfiltration

**Questions for Each Group:**
1. What specific technical mechanism does IAPS describe for this attack?
2. Why are AI workloads particularly vulnerable compared to traditional systems?
3. What defensive measures does IAPS recommend?

**Cross-Group Analysis**: After presentations, discuss:
- Which attack vector is most cost-effective for adversaries?
- Which is hardest to detect once deployed?
- Which requires the most sophisticated adversary capabilities?

<details>
<summary><b>IAPS Attack Vector Analysis</b></summary>

**Side-Channel Attacks:**
- **Mechanism**: Measure electromagnetic/power emissions to extract secrets
- **AI Vulnerability**: AI hardware is likely poorly defended, and its non-public designs make it hard for independent researchers to study (p. 1)
- **Defense**: Block the emissions or add noise to them. Commercial GPUs don't seem to offer either (p. 18)

**Supply Chain Vulnerabilities:**
- **Mechanism**: Hardware tampering at the factory or on the way to the data center creates persistent backdoors (pp. 19, 26-27)
- **AI Vulnerability**: Geographic concentration of manufacturing in potentially adversarial nations
- **Defense**: Trusted supplier diversification, component verification, secure sourcing

**Weight Exfiltration:**
- **Mechanism**: High-value terabyte-scale assets transferred through various channels
- **AI Vulnerability**: Once stolen, weights "can easily be deployed" (p. 2). But their size makes them easier to defend than other IP (p. 19)
- **Defense**: IAPS says that each way out (main network, management network, covert channel) "requires stronger defenses" (p. 19), but names none. Our examples: network monitoring, data loss prevention, isolated networks

**IAPS on the supply chain**: "Hardware and components manufactured in China are especially risky, but products made elsewhere may also be susceptible." (p. 2)

</details>

#### Optional Exercise 1.5.S4: IAPS Policy Framework Implementation

> **Difficulty**: 3/5
> **Importance**: 3/5

**Task**: Read the four policy recommendations in the IAPS report (pp. 2-3, details pp. 20-28).

**Implementation Scenario**: You advise a government that wants its country's AI data centers to be secure. Using the IAPS recommendations, design an implementation plan:

1. **Security Standards**: How would you implement an AI data center security standard that is "developed in phases" (p. 2, details p. 21)?
2. **R&D Investment**: What specific defensive technologies would you prioritize for DARPA-style funding?
3. **Intelligence Sharing**: What incident reporting requirements would you establish?
4. **Supply Chain Decoupling**: How quickly could you shift away from potentially compromised suppliers?

**Discussion Questions:**
- Which IAPS recommendation would have the highest immediate impact?
- Which faces the greatest implementation challenges?
- How do the IAPS recommendations align with or differ from RAND's SL framework?

<details>
<summary><b>Example Answer (ours: IAPS gives no time frames)</b></summary>

**1. Security Standards (6-12 months):**
- Map current practices to maturity model (similar to RAND SL1-SL5)
- Establish certification requirements for government procurement
- Create vendor security credential demonstration programs

**2. R&D Investment (Ongoing):**
- **Side-channel hardening**: Hardware-level countermeasures for AI accelerators
- **Supply chain security**: Component verification and trusted manufacturing
- **Exfiltration prevention**: AI-enhanced monitoring and data loss prevention

**3. Intelligence Sharing (3-6 months):**
- Mandatory incident reporting for model weight compromise
- Declassified threat intelligence sharing with private sector
- Industry threat sharing communities ("Most AI companies are not currently required to report incidents", p. 2)

**4. Supply Chain Decoupling (2-5 years):**
- Map critical component dependencies by country of origin
- Establish trusted supplier networks in allied nations
- Create redundant sourcing for security-critical components

</details>

---

## Synthesis Exercise: Cross-Report Integration (10 minutes)

### Final Group Discussion

**Integration Questions:**
1. How do the RAND Security Levels (SL1-SL5) map to the IAPS policy recommendations?
2. Where do the two frameworks contradict or provide conflicting guidance?
3. What's missing from both reports that your organization would need to know?

**Priority Ranking Exercise**: Based on your analysis of both documents, rank these implementation priorities:

| Priority | Recommendation | Source | Timeline | Rationale |
|----------|---------------|--------|----------|-----------|
| 1 | ? | ? | ? | ? |
| 2 | ? | ? | ? | ? |
| 3 | ? | ? | ? | ? |
| 4 | ? | ? | ? | ? |
| 5 | ? | ? | ? | ? |

---

## Key Takeaways from Document Analysis

### What We Learned from RAND:
- [ ] Threat actor classification (OC1-OC5) provides structured approach to defensive planning
- [ ] Security levels (SL1-SL5) offer progressive protection matching threat environment
- [ ] Model weight value proposition creates unique security requirements vs. traditional IP

### What We Learned from IAPS:
- [ ] Three critical attack vectors require immediate policy attention
- [ ] Four-point policy framework provides government-industry coordination structure  
- [ ] Current data center security practices insufficient for AI-specific threats

### Implementation Priorities for Your Organization:
- [ ] **Immediate (0-6 months)**: _[Fill based on discussion]_
- [ ] **Short-term (6-18 months)**: _[Fill based on discussion]_
- [ ] **Medium-term (1-3 years)**: _[Fill based on discussion]_
- [ ] **Long-term (3-5 years)**: _[Fill based on discussion]_

---

## Further Exploration

### For Deeper Technical Understanding:
- **RAND Report Appendices**: Attack vectors (A), detailed controls (B), controls compared across levels (C)
  - Full report: https://www.rand.org/content/dam/rand/pubs/research_reports/RRA2800/RRA2849-1/RAND_RRA2849-1.pdf
- **IAPS, pp. 22-24**: Which defenses still need research
  - Full report: https://www.iaps.ai/s/Accelerating-AI-Data-Center-Security.pdf
### For Policy Implementation:
- **NIST AI Risk Management Framework**: https://www.nist.gov/itl/ai-risk-management-framework
- **NSA Commercial Solutions for Classified**: https://www.nsa.gov/resources/everyone/csfc/
- **Industry Working Groups**: 
  - MLSecOps: https://community.mlsecops.com/
  - AI Village: https://aivillage.org/
  - OWASP ML Security: https://owasp.org/www-project-machine-learning-security-top-10/

### Additional Context Documents:
- **IAPS Organization**: https://www.iaps.ai/
- **OpenTitan Hardware Root of Trust**: https://opentitan.org/

---

*This discussion format ensures direct engagement with the source documents while building practical understanding through guided analysis and group interaction.*
