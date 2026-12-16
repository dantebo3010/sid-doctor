(function (root, factory) {
  "use strict";
  var api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  }
  if (root && typeof root === "object") {
    root.SidDoctorBrowserAudit = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  var LIMITS = Object.freeze({
    MAX_ROWS: 50000,
    MAX_LEVELS: 32,
    MAX_TOKEN_VALUE: 999999,
    MAX_CODEBOOK_SIZE: 1000000
  });

  var SYNTHETIC_EXAMPLE_PLAIN = [
    "0, 0, 1",
    "0, 0, 1",
    "0, 0, 2",
    "0, 1, 0",
    "0, 1, 0",
    "0, 1, 0",
    "1, 0, 2",
    "1, 1, 3",
    "1, 2, 1",
    "2, 0, 0",
    "2, 2, 2",
    "2, 2, 3"
  ].join("\n");

  var CODE_KEYS = ["sid", "semantic_id", "code", "codes"];
  var ID_KEYS = ["id", "item_id"];

  function parseNonNegativeIntToken(raw, lineNum, levelIdx) {
    if (/^-\d+$/.test(raw)) {
      throw new Error(
        "Line " + lineNum + ", level " + levelIdx + ": negative token \"" + raw + "\" is not allowed."
      );
    }
    if (!/^\d+$/.test(raw)) {
      throw new Error(
        "Line " + lineNum + ", level " + levelIdx + ": non-integer token \"" + raw + "\"."
      );
    }
    var val = Number(raw);
    if (!Number.isSafeInteger(val) || val > LIMITS.MAX_TOKEN_VALUE) {
      throw new Error(
        "Line " + lineNum + ", level " + levelIdx + ": token " + raw +
        " exceeds browser cap (" + LIMITS.MAX_TOKEN_VALUE + ")."
      );
    }
    return val;
  }

  function parsePlainLine(trimmed, lineNum) {
    if (trimmed.charAt(0) === "," || trimmed.charAt(trimmed.length - 1) === ",") {
      throw new Error("Line " + lineNum + ": leading or trailing comma.");
    }
    if (/,\s*,/.test(trimmed)) {
      throw new Error("Line " + lineNum + ": empty token between commas.");
    }
    var parts = trimmed.split(/\s*,\s*|\s+/);
    if (parts.length === 0) {
      throw new Error("Line " + lineNum + ": empty semantic ID.");
    }
    if (parts.length > LIMITS.MAX_LEVELS) {
      throw new Error(
        "Line " + lineNum + ": " + parts.length + " levels exceeds browser cap (" +
        LIMITS.MAX_LEVELS + ")."
      );
    }
    var code = new Array(parts.length);
    for (var i = 0; i < parts.length; i++) {
      code[i] = parseNonNegativeIntToken(parts[i], lineNum, i);
    }
    return code;
  }

  function parseJsonlLine(trimmed, lineNum, seenIds) {
    var obj;
    try {
      obj = JSON.parse(trimmed);
    } catch (err) {
      throw new Error("Line " + lineNum + ": invalid JSON (" + err.message + ").");
    }
    if (obj === null || typeof obj !== "object" || Array.isArray(obj)) {
      throw new Error("Line " + lineNum + ": JSONL row must be a JSON object.");
    }

    var presentIdKeys = [];
    for (var i = 0; i < ID_KEYS.length; i++) {
      if (Object.prototype.hasOwnProperty.call(obj, ID_KEYS[i])) {
        presentIdKeys.push(ID_KEYS[i]);
      }
    }
    if (presentIdKeys.length > 1) {
      throw new Error(
        "Line " + lineNum + ": multiple ID keys present (" + presentIdKeys.join(", ") + ")."
      );
    }
    if (presentIdKeys.length === 1) {
      var idVal = obj[presentIdKeys[0]];
      if (typeof idVal !== "string" || idVal.trim() === "") {
        throw new Error(
          "Line " + lineNum + ": \"" + presentIdKeys[0] + "\" must be a non-empty string."
        );
      }
      if (seenIds.has(idVal)) {
        throw new Error("Line " + lineNum + ": duplicate item ID \"" + idVal + "\".");
      }
      seenIds.add(idVal);
    }

    var presentCodeKeys = [];
    for (var j = 0; j < CODE_KEYS.length; j++) {
      if (Object.prototype.hasOwnProperty.call(obj, CODE_KEYS[j])) {
        presentCodeKeys.push(CODE_KEYS[j]);
      }
    }
    if (presentCodeKeys.length === 0) {
      throw new Error(
        "Line " + lineNum + ": JSONL object must contain one of " + CODE_KEYS.join(", ") + "."
      );
    }
    if (presentCodeKeys.length > 1) {
      throw new Error(
        "Line " + lineNum + ": multiple code keys present (" + presentCodeKeys.join(", ") + ")."
      );
    }

    var rawCode = obj[presentCodeKeys[0]];
    if (!Array.isArray(rawCode) || rawCode.length === 0) {
      throw new Error(
        "Line " + lineNum + ": \"" + presentCodeKeys[0] + "\" must be a non-empty array of non-negative integers."
      );
    }
    if (rawCode.length > LIMITS.MAX_LEVELS) {
      throw new Error(
        "Line " + lineNum + ": " + rawCode.length + " levels exceeds browser cap (" +
        LIMITS.MAX_LEVELS + ")."
      );
    }

    var code = new Array(rawCode.length);
    for (var lvl = 0; lvl < rawCode.length; lvl++) {
      var tok = rawCode[lvl];
      if (typeof tok !== "number" || !Number.isInteger(tok)) {
        throw new Error(
          "Line " + lineNum + ", level " + lvl + ": token must be an integer."
        );
      }
      if (tok < 0) {
        throw new Error(
          "Line " + lineNum + ", level " + lvl + ": negative token " + tok + " is not allowed."
        );
      }
      if (!Number.isSafeInteger(tok) || tok > LIMITS.MAX_TOKEN_VALUE) {
        throw new Error(
          "Line " + lineNum + ", level " + lvl + ": token " + tok +
          " exceeds browser cap (" + LIMITS.MAX_TOKEN_VALUE + ")."
        );
      }
      code[lvl] = tok;
    }
    return code;
  }

  function parsePastedSids(text) {
    if (typeof text !== "string") {
      throw new Error("Input must be text.");
    }
    var rawLines = text.split(/\r\n|\n|\r/);
    var codes = [];
    var lineNumbers = [];
    var expectedLevels = null;
    var firstLineNum = null;
    var mode = null; // "plain" or "jsonl"
    var seenIds = new Set();

    for (var idx = 0; idx < rawLines.length; idx++) {
      var lineNum = idx + 1;
      var trimmed = rawLines[idx].trim();
      if (trimmed === "") {
        continue;
      }

      if (codes.length >= LIMITS.MAX_ROWS) {
        throw new Error(
          "Line " + lineNum + ": exceeds browser row cap (" + LIMITS.MAX_ROWS +
          " items). Use the CLI `sid-doctor audit <file>` for larger catalogs."
        );
      }

      if (mode === null) {
        mode = trimmed.charAt(0) === "{" ? "jsonl" : "plain";
      }

      var code = mode === "jsonl"
        ? parseJsonlLine(trimmed, lineNum, seenIds)
        : parsePlainLine(trimmed, lineNum);

      if (expectedLevels === null) {
        expectedLevels = code.length;
        firstLineNum = lineNum;
      } else if (code.length !== expectedLevels) {
        throw new Error(
          "Line " + lineNum + ": expected " + expectedLevels +
          " level(s) (matching line " + firstLineNum + "), got " + code.length + "."
        );
      }

      codes.push(code);
      lineNumbers.push(lineNum);
    }

    if (codes.length === 0) {
      throw new Error("No semantic IDs found. Paste at least one non-blank line.");
    }

    return {
      codes: codes,
      lineNumbers: lineNumbers,
      levels: expectedLevels,
      format: mode
    };
  }

  function parseOptionalCodebookSize(rawK) {
    if (rawK === null || rawK === undefined) {
      return null;
    }
    if (typeof rawK === "string") {
      var trimmed = rawK.trim();
      if (trimmed === "") {
        return null;
      }
      if (/^-\d+$/.test(trimmed)) {
        throw new Error("Codebook size K must be a positive integer (>= 1), got " + trimmed + ".");
      }
      if (!/^\d+$/.test(trimmed)) {
        throw new Error("Codebook size K must be a positive integer (>= 1), got \"" + trimmed + "\".");
      }
      var parsed = Number(trimmed);
      if (!Number.isSafeInteger(parsed) || parsed < 1) {
        throw new Error("Codebook size K must be a positive integer (>= 1), got " + trimmed + ".");
      }
      if (parsed > LIMITS.MAX_CODEBOOK_SIZE) {
        throw new Error(
          "Codebook size K (" + parsed + ") exceeds browser cap (" + LIMITS.MAX_CODEBOOK_SIZE + ")."
        );
      }
      return parsed;
    }
    if (typeof rawK === "number") {
      if (!Number.isInteger(rawK) || rawK < 1) {
        throw new Error("Codebook size K must be a positive integer (>= 1), got " + rawK + ".");
      }
      if (rawK > LIMITS.MAX_CODEBOOK_SIZE) {
        throw new Error(
          "Codebook size K (" + rawK + ") exceeds browser cap (" + LIMITS.MAX_CODEBOOK_SIZE + ")."
        );
      }
      return rawK;
    }
    throw new Error("Codebook size K must be a positive integer (>= 1).");
  }

  function safeRatioFromProduct(numerator, sizes) {
    var idSpaceBig = BigInt(1);
    var logDenom = 0;
    for (var i = 0; i < sizes.length; i++) {
      idSpaceBig *= BigInt(sizes[i]);
      logDenom += Math.log(sizes[i]);
    }
    if (numerator === 0) {
      return {
        idSpaceSizeStr: idSpaceBig.toString(),
        ratio: 0
      };
    }
    var ratio;
    if (idSpaceBig <= BigInt(Number.MAX_SAFE_INTEGER)) {
      ratio = numerator / Number(idSpaceBig);
    } else {
      var logRatio = Math.log(numerator) - logDenom;
      ratio = logRatio < -745 ? 0 : Math.exp(logRatio);
    }
    return {
      idSpaceSizeStr: idSpaceBig.toString(),
      ratio: ratio
    };
  }

  function auditParsedSids(parsed, optionalK) {
    var codes = parsed.codes;
    var lineNumbers = parsed.lineNumbers;
    var nItems = codes.length;
    var levels = parsed.levels;
    var k = parseOptionalCodebookSize(optionalK);

    var codebookSizes = new Array(levels);
    var codebookSizeSource;
    var codebookInferred;

    if (k === null) {
      codebookSizeSource = "inferred";
      codebookInferred = true;
      for (var lvl = 0; lvl < levels; lvl++) {
        var maxTok = 0;
        for (var i = 0; i < nItems; i++) {
          if (codes[i][lvl] > maxTok) {
            maxTok = codes[i][lvl];
          }
        }
        codebookSizes[lvl] = maxTok + 1;
      }
    } else {
      codebookSizeSource = "user";
      codebookInferred = false;
      for (var r = 0; r < nItems; r++) {
        for (var c = 0; c < levels; c++) {
          if (codes[r][c] >= k) {
            throw new Error(
              "Line " + lineNumbers[r] + ", level " + c + ": token " + codes[r][c] +
              " is >= codebook size K=" + k + "."
            );
          }
        }
      }
      for (var l = 0; l < levels; l++) {
        codebookSizes[l] = k;
      }
    }

    // 1. Exact collision & suffix metrics
    var baseCounts = new Map();
    for (var idx = 0; idx < nItems; idx++) {
      var key = codes[idx].join(",");
      baseCounts.set(key, (baseCounts.get(key) || 0) + 1);
    }

    var uniqueBaseCodes = baseCounts.size;
    var collisionCount = nItems - uniqueBaseCodes;
    var collisionRate = collisionCount / nItems;
    var collidingBuckets = 0;
    var collidingItems = 0;
    var maxBucketSize = 0;

    baseCounts.forEach(function (count) {
      if (count > maxBucketSize) {
        maxBucketSize = count;
      }
      if (count >= 2) {
        collidingBuckets += 1;
        collidingItems += count;
      }
    });

    var collidingItemRate = collidingItems / nItems;
    var itemsNeedingSuffix = collidingItems;
    var minSuffixAlphabetSize = maxBucketSize >= 2 ? maxBucketSize : 0;

    // 2. Per-level codebook usage & token entropy
    var perLevel = new Array(levels);
    var utilSum = 0;
    for (var lv = 0; lv < levels; lv++) {
      var sizeK = codebookSizes[lv];
      var tokCounts = new Map();
      for (var row = 0; row < nItems; row++) {
        var t = codes[row][lv];
        tokCounts.set(t, (tokCounts.get(t) || 0) + 1);
      }
      var used = tokCounts.size;
      var dead = sizeK - used;
      var util = used / sizeK;
      utilSum += util;

      var entropy = 0;
      tokCounts.forEach(function (cnt) {
        var p = cnt / nItems;
        if (p > 0) {
          entropy -= p * Math.log2(p);
        }
      });
      var maxEntropy = sizeK > 1 ? Math.log2(sizeK) : 0;
      var normEntropy = maxEntropy > 0 ? entropy / maxEntropy : 0;

      perLevel[lv] = {
        level: lv,
        codebook_size: sizeK,
        used_codes: used,
        dead_codes: dead,
        utilization: util,
        entropy_bits: entropy,
        max_entropy_bits: maxEntropy,
        normalized_entropy: normEntropy
      };
    }
    var meanUtilization = utilSum / levels;

    // 3. Exact ID-space size, coverage, and uniform unconstrained invalid rate
    var space = safeRatioFromProduct(uniqueBaseCodes, codebookSizes);
    var catalogCoverage = space.ratio;
    var exactUniformInvalid = 1 - catalogCoverage;

    return {
      format: parsed.format,
      n_items: nItems,
      levels: levels,
      codebook_sizes: codebookSizes,
      codebook_size_source: codebookSizeSource,
      codebook_inferred: codebookInferred,
      unique_base_codes: uniqueBaseCodes,
      collision_count: collisionCount,
      collision_rate: collisionRate,
      colliding_buckets: collidingBuckets,
      colliding_items: collidingItems,
      colliding_item_rate: collidingItemRate,
      max_bucket_size: maxBucketSize,
      items_needing_suffix: itemsNeedingSuffix,
      min_suffix_alphabet_size: minSuffixAlphabetSize,
      per_level: perLevel,
      mean_codebook_utilization: meanUtilization,
      id_space_size_str: space.idSpaceSizeStr,
      catalog_coverage: catalogCoverage,
      exact_uniform_unconstrained_invalid_rate: exactUniformInvalid,
      trie_constrained_invalid_rate: 0.0,
      trie_constrained_label: "0.00% (by construction)",
      metrics_mode: "exact"
    };
  }

  function auditPastedText(text, optionalK) {
    var parsed = parsePastedSids(text);
    return auditParsedSids(parsed, optionalK);
  }

  // --- Formatting & DOM binding (textContent only) ---

  function formatBigIntString(str) {
    if (str.length > 15) {
      var lead = str.charAt(0) + "." + str.slice(1, 3);
      return lead + "e+" + (str.length - 1);
    }
    return str.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  }

  function pct(val, digits) {
    return (val * 100).toFixed(digits) + "%";
  }

  function clearNode(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function makeStatCard(label, valueText, colorVar) {
    var card = document.createElement("div");
    card.className = "stat";
    var kEl = document.createElement("div");
    kEl.className = "k";
    kEl.textContent = label;
    var vEl = document.createElement("div");
    vEl.className = "v";
    vEl.textContent = valueText;
    if (colorVar) {
      vEl.style.color = colorVar;
    }
    card.appendChild(kEl);
    card.appendChild(vEl);
    return card;
  }

  function mountBrowserAudit(doc) {
    var textarea = doc.getElementById("audit-input");
    var kInput = doc.getElementById("audit-k");
    var runBtn = doc.getElementById("audit-run-btn");
    var exampleBtn = doc.getElementById("audit-example-btn");
    var inferredBtn = doc.getElementById("audit-inferred-btn");
    var clearBtn = doc.getElementById("audit-clear-btn");
    var errBox = doc.getElementById("audit-error");
    var resultsBox = doc.getElementById("audit-results");
    var caveatBox = doc.getElementById("audit-inferred-caveat");
    var statsGrid = doc.getElementById("audit-stats");
    var summaryNote = doc.getElementById("audit-summary-note");
    var levelTbody = doc.getElementById("audit-level-tbody");

    if (!textarea || !runBtn || !resultsBox) {
      return;
    }

    function showError(msg) {
      errBox.textContent = msg;
      errBox.style.display = "block";
      resultsBox.style.display = "none";
    }

    function renderReport(rep) {
      errBox.style.display = "none";
      resultsBox.style.display = "block";

      if (rep.codebook_inferred) {
        caveatBox.textContent =
          "Inferred codebook size caveat: K was left blank, so per-level codebook sizes were inferred as max(token)+1 (" +
          rep.codebook_sizes.join(", ") +
          "). Dead codes above the observed max token are invisible, and ID-space size / coverage reflect only the inferred range. Enter an explicit K above for exact utilization and coverage.";
        caveatBox.style.display = "block";
      } else {
        caveatBox.style.display = "none";
      }

      clearNode(statsGrid);
      statsGrid.appendChild(
        makeStatCard("Items / Levels", rep.n_items.toLocaleString("en-US") + " / L=" + rep.levels)
      );
      statsGrid.appendChild(
        makeStatCard(
          "Unique Base Codes",
          rep.unique_base_codes.toLocaleString("en-US") + " / " + rep.n_items.toLocaleString("en-US")
        )
      );
      statsGrid.appendChild(
        makeStatCard(
          "Pre-Suffix Collisions",
          pct(rep.collision_rate, 2),
          rep.collision_count > 0 ? "var(--amber)" : "var(--emerald)"
        )
      );
      statsGrid.appendChild(
        makeStatCard(
          "Colliding Buckets / Max",
          rep.colliding_buckets.toLocaleString("en-US") + " / max " + rep.max_bucket_size.toLocaleString("en-US")
        )
      );
      statsGrid.appendChild(
        makeStatCard("Exact Coverage", pct(rep.catalog_coverage, 4), "var(--indigo)")
      );
      statsGrid.appendChild(
        makeStatCard(
          "Uniform Invalid (1-cov)",
          pct(rep.exact_uniform_unconstrained_invalid_rate, 4),
          "var(--rose)"
        )
      );
      statsGrid.appendChild(
        makeStatCard("Trie-Constrained Invalid", rep.trie_constrained_label, "var(--emerald)")
      );
      statsGrid.appendChild(
        makeStatCard("Mean Codebook Util.", pct(rep.mean_codebook_utilization, 2))
      );

      var suffixPart = rep.collision_count > 0
        ? rep.collision_count.toLocaleString("en-US") + " duplicate base ID(s); " +
          rep.colliding_items.toLocaleString("en-US") + "/" + rep.n_items.toLocaleString("en-US") +
          " (" + pct(rep.colliding_item_rate, 2) + ") items in colliding buckets; min suffix alphabet " +
          rep.min_suffix_alphabet_size.toLocaleString("en-US") + "."
        : "Zero pre-suffix collisions (every item has a unique base code; no suffix needed).";

      summaryNote.textContent =
        "Parsed " + rep.n_items.toLocaleString("en-US") + " SID(s) (" +
        (rep.format === "jsonl" ? "JSONL" : "plain text") + ", L=" + rep.levels +
        ", codebook sizes [" + rep.codebook_sizes.join(", ") + "] " + rep.codebook_size_source +
        ", ID space " + formatBigIntString(rep.id_space_size_str) + "). " + suffixPart;

      clearNode(levelTbody);
      for (var i = 0; i < rep.per_level.length; i++) {
        var lv = rep.per_level[i];
        var tr = doc.createElement("tr");
        var cells = [
          "L" + lv.level,
          lv.codebook_size.toLocaleString("en-US") + (rep.codebook_inferred ? " (inferred)" : ""),
          lv.used_codes.toLocaleString("en-US"),
          lv.dead_codes.toLocaleString("en-US"),
          pct(lv.utilization, 2),
          lv.entropy_bits.toFixed(3) + " / " + lv.max_entropy_bits.toFixed(3),
          pct(lv.normalized_entropy, 2)
        ];
        for (var c = 0; c < cells.length; c++) {
          var td = doc.createElement("td");
          td.textContent = cells[c];
          tr.appendChild(td);
        }
        levelTbody.appendChild(tr);
      }
    }

    function runAudit() {
      try {
        var report = auditPastedText(textarea.value, kInput ? kInput.value : "");
        renderReport(report);
      } catch (err) {
        showError(err && err.message ? err.message : String(err));
      }
    }

    runBtn.addEventListener("click", runAudit);

    if (exampleBtn) {
      exampleBtn.addEventListener("click", function () {
        textarea.value = SYNTHETIC_EXAMPLE_PLAIN;
        if (kInput) kInput.value = "4";
        runAudit();
      });
    }

    if (inferredBtn) {
      inferredBtn.addEventListener("click", function () {
        if (textarea.value.trim() === "") {
          textarea.value = SYNTHETIC_EXAMPLE_PLAIN;
        }
        if (kInput) kInput.value = "";
        runAudit();
      });
    }

    if (clearBtn) {
      clearBtn.addEventListener("click", function () {
        textarea.value = "";
        if (kInput) kInput.value = "";
        errBox.style.display = "none";
        resultsBox.style.display = "none";
        textarea.focus();
      });
    }

    // Run once on initial prefilled synthetic example
    if (textarea.value.trim() !== "") {
      runAudit();
    }
  }

  if (typeof document !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", function () {
        mountBrowserAudit(document);
      });
    } else {
      mountBrowserAudit(document);
    }
  }

  return {
    LIMITS: LIMITS,
    SYNTHETIC_EXAMPLE_PLAIN: SYNTHETIC_EXAMPLE_PLAIN,
    parsePastedSids: parsePastedSids,
    parseOptionalCodebookSize: parseOptionalCodebookSize,
    auditParsedSids: auditParsedSids,
    auditPastedText: auditPastedText,
    mountBrowserAudit: mountBrowserAudit
  };
});
