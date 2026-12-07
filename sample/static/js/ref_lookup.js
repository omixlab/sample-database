/**
 * Shared bidirectional DOI <-> PMID lookup helper for all sAMPle data submission
 * and administrator review forms.
 */
(function (global) {
    "use strict";

    const DOI_RE = /\b(10\.\d{4,9}\/[^\s"<>,;]*[^\s"<>,;.])/i;
    const BARE_PMID_RE = /^\d{1,9}$/;
    const EXPLICIT_PMID_RE = /(?:\bPMID\s*[:#]?\s*|pubmed\.ncbi\.nlm\.nih\.gov\/|\/pubmed\/)(\d{1,9})\b/i;

    function extractDoi(text) {
        if (!text) return "";
        const m = String(text).match(DOI_RE);
        return m ? m[1].toLowerCase().replace(/\.+$/, "") : "";
    }

    function extractPmid(text) {
        if (!text) return "";
        const raw = String(text).trim();
        if (BARE_PMID_RE.test(raw)) {
            const cleaned = raw.replace(/^0+/, "");
            return cleaned || "";
        }
        const m = raw.match(EXPLICIT_PMID_RE);
        if (!m) return "";
        return m[1].replace(/^0+/, "") || "";
    }

    function formatRefText(title, doi, pmid) {
        const parts = [];
        if (title) parts.push(title);
        if (doi) parts.push("DOI: " + doi);
        if (pmid) parts.push("PMID: " + pmid);
        return parts.join(" | ");
    }

    async function fetchPair({ doi = "", pmid = "", query = "" }) {
        const params = new URLSearchParams();
        if (doi) params.set("doi", doi);
        if (pmid) params.set("pmid", pmid);
        if (query) params.set("q", query);
        const resp = await fetch("/submissions/reference-lookup?" + params.toString(), {
            headers: { "Accept": "application/json" },
        });
        if (!resp.ok) throw new Error("Lookup failed");
        return resp.json();
    }

    /**
     * Binds bidirectional DOI <-> PMID lookup onto a set of inputs.
     * Options: { doiInput, pmidInput, refInput, statusEl, lookupBtn, onChange }
     */
    function bindPair(opts) {
        const doiInput = opts.doiInput;
        const pmidInput = opts.pmidInput;
        const refInput = opts.refInput || null;
        const statusEl = opts.statusEl || null;
        const lookupBtn = opts.lookupBtn || null;
        const onChange = typeof opts.onChange === "function" ? opts.onChange : null;

        if (!doiInput || !pmidInput) return;

        let reqSeq = 0;
        let debounceTimer = null;
        let lastLookedDoi = "";
        let lastLookedPmid = "";

        function setStatus(msg, cls) {
            if (!statusEl) return;
            statusEl.textContent = msg || "";
            statusEl.className = "small mt-1 " + (cls || "text-muted");
        }

        function syncRefSummary(data) {
            if (!refInput) return;
            const cur = (refInput.value || "").trim();
            const isAuto = refInput.dataset.autoFilled === "1" || cur === "" || cur.startsWith("DOI:") || cur.startsWith("PMID:");
            if (isAuto) {
                const text = (data && data.reference) ? data.reference : formatRefText("", doiInput.value.trim(), pmidInput.value.trim());
                if (text) {
                    refInput.value = text;
                    refInput.dataset.autoFilled = "1";
                }
            }
        }

        async function runLookup(source) {
            const rawDoi = (doiInput.value || "").trim();
            const rawPmid = (pmidInput.value || "").trim();
            const cleanDoi = extractDoi(rawDoi);
            const cleanPmid = extractPmid(rawPmid);

            if (source === "doi" && !cleanDoi) {
                if (onChange) onChange();
                return;
            }
            if (source === "pmid" && !cleanPmid) {
                if (onChange) onChange();
                return;
            }
            if (!cleanDoi && !cleanPmid) {
                if (onChange) onChange();
                return;
            }

            if (source === "doi" && cleanDoi === lastLookedDoi && cleanPmid) {
                if (onChange) onChange();
                return;
            }
            if (source === "pmid" && cleanPmid === lastLookedPmid && cleanDoi) {
                if (onChange) onChange();
                return;
            }

            const mySeq = ++reqSeq;
            setStatus(
                source === "doi" ? "Searching PubMed for matching PMID..." :
                source === "pmid" ? "Searching PubMed/CrossRef for matching DOI..." :
                "Looking up DOI / PMID...",
                "text-info"
            );

            try {
                const payload = source === "doi"
                    ? { doi: cleanDoi }
                    : source === "pmid"
                    ? { pmid: cleanPmid }
                    : { doi: cleanDoi, pmid: cleanPmid };
                const data = await fetchPair(payload);
                if (mySeq !== reqSeq) return;

                if (data.doi) {
                    doiInput.value = data.doi;
                    lastLookedDoi = data.doi;
                } else if (cleanDoi) {
                    lastLookedDoi = cleanDoi;
                }
                if (data.pmid) {
                    pmidInput.value = data.pmid;
                    lastLookedPmid = data.pmid;
                } else if (cleanPmid) {
                    lastLookedPmid = cleanPmid;
                }
                syncRefSummary(data);

                if (data.doi && data.pmid) {
                    const meta = data.title ? (" — " + data.title.slice(0, 80) + (data.title.length > 80 ? "..." : "")) : "";
                    setStatus("Resolved DOI " + data.doi + " <-> PMID " + data.pmid + meta, "text-success");
                } else if (source === "doi" && !data.pmid) {
                    setStatus("DOI recognized (" + (data.doi || cleanDoi) + "); no matching PubMed ID found.", "text-muted");
                } else if (source === "pmid" && !data.doi) {
                    setStatus("PMID recognized (" + (data.pmid || cleanPmid) + "); no matching DOI found.", "text-muted");
                } else {
                    setStatus("", "text-muted");
                }
                if (onChange) onChange(data);
            } catch (_) {
                if (mySeq !== reqSeq) return;
                setStatus("Could not reach reference lookup service right now.", "text-warning");
                if (onChange) onChange();
            }
        }

        function scheduleLookup(source) {
            clearTimeout(debounceTimer);
            debounceTimer = setTimeout(() => runLookup(source), 450);
        }

        doiInput.addEventListener("input", () => {
            const parsed = extractDoi(doiInput.value);
            if (parsed && parsed !== lastLookedDoi) {
                pmidInput.value = pmidInput.value && lastLookedDoi && parsed !== lastLookedDoi ? "" : pmidInput.value;
            }
            if (onChange) onChange();
            if (parsed) scheduleLookup("doi");
        });
        doiInput.addEventListener("change", () => runLookup("doi"));

        pmidInput.addEventListener("input", () => {
            const parsed = extractPmid(pmidInput.value);
            if (parsed && parsed !== lastLookedPmid) {
                doiInput.value = doiInput.value && lastLookedPmid && parsed !== lastLookedPmid ? "" : doiInput.value;
            }
            if (onChange) onChange();
            if (parsed) scheduleLookup("pmid");
        });
        pmidInput.addEventListener("change", () => runLookup("pmid"));

        if (refInput) {
            refInput.addEventListener("input", () => {
                refInput.dataset.autoFilled = "0";
                const d = extractDoi(refInput.value);
                const stripped = refInput.value.replace(DOI_RE, " ");
                const p = extractPmid(stripped);
                if (d && !doiInput.value.trim()) {
                    doiInput.value = d;
                    scheduleLookup("doi");
                } else if (p && !pmidInput.value.trim()) {
                    pmidInput.value = p;
                    scheduleLookup("pmid");
                }
                if (onChange) onChange();
            });
        }

        if (lookupBtn) {
            lookupBtn.addEventListener("click", () => {
                if (extractDoi(doiInput.value) && !extractPmid(pmidInput.value)) {
                    runLookup("doi");
                } else if (extractPmid(pmidInput.value) && !extractDoi(doiInput.value)) {
                    runLookup("pmid");
                } else {
                    runLookup("both");
                }
            });
        }
    }

    global.SampleRefLookup = {
        extractDoi,
        extractPmid,
        formatRefText,
        fetchPair,
        bindPair,
    };
})(window);
