# Telugu Language Coverage & Known Limitations

## 1. Script & Domain Representation
- **Primary Script:** Standard Telugu Unicode block (`U+0C00` to `U+0C7F`).
- **Code-Switching ("Tenglish"):** Rural patient queries frequently mix Romanized English clinical terms (`BP`, `sugar`, `IVF`, `ORS`, `CPR`, `tablets`) with Telugu inflections (`తీసుకోవాలి`, `చెప్పండి`).
- **Strata in Existing Splits:** The curated JSONL corpus focuses heavily on standardized Coastal Andhra / Standard Telugu register across maternal health, chronic care (diabetes/hypertension), infectious disease (dengue/malaria/HIV ART), and acute emergency triage (`108` referral).

## 2. Documented Morphological & Dialect Gaps
1. **Dialect Coverage:** Telangana, Rayalaseema, and tribal/agency colloquial idioms are underrepresented relative to textbook standard written Telugu (`గ్రాంథిక/ప్రామాణిక తెలుగు`).
2. **Tokenizer Fertility & Byte-Level Fragmentation:**
   - Small byte-level BPE English models (`sshleifer/tiny-gpt2`) split each Telugu UTF-8 character across multiple byte tokens, inflating sequence length 4x–8x relative to English and causing aggressive context truncation if `max_seq_length` is small.
   - Dedicated multilingual tokenizers such as `Qwen/Qwen2.5-3B-Instruct` compress Telugu significantly better, though agglutinative case suffixes (`-లో`, `-తో`, `-కి`, `-వల్ల`) still produce higher token fertility than English prose.
3. **Low-Sample Generalization:** Current curated splits are compact (`< 100` curated high-signal clinical instructions). They are sufficient for reproducible post-training methodology, overfitting/forgetting verification, and CPU smoke pipelines, **not** pretraining or claiming clinical deployment readiness.
