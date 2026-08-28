(() => {
  "use strict";

  const SIZE = 96;
  const canvas = document.getElementById("scan-canvas");
  const ctx = canvas.getContext("2d");
  const shift = document.getElementById("shift");
  const boundary = document.getElementById("boundary");
  let preset = "clean";

  const cases = {
    clean: {
      title: "Usable overlap, small localization error",
      copy: "Global overlap is strong and both lesions are found. Boundary distance still reveals a small contour offset.",
      shift: 1, boundary: 0
    },
    boundary: {
      title: "Tumor burden is systematically understated",
      copy: "Every contour sits inside the reference. Lesions are detected, but volume and treatment-margin estimates may be biased low.",
      shift: 1, boundary: -4
    },
    missed: {
      title: "High overlap hides one missed lesion",
      copy: "Large lesion dominates Dice. Object-level recall exposes the missed satellite that voxel overlap discounts.",
      shift: 1, boundary: 0
    },
    false: {
      title: "Extra prediction may trigger unnecessary review",
      copy: "Primary lesions are covered, but one unsupported object creates false-positive volume and downstream workload.",
      shift: 1, boundary: 1
    }
  };

  const circle = (mask, cx, cy, radius) => {
    for (let y = 0; y < SIZE; y += 1) {
      for (let x = 0; x < SIZE; x += 1) {
        if ((x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2) mask[y * SIZE + x] = 1;
      }
    }
  };

  function makeMasks() {
    const gt = new Uint8Array(SIZE * SIZE);
    const pred = new Uint8Array(SIZE * SIZE);
    circle(gt, 57, 46, 12);
    circle(gt, 37, 63, 5);
    const delta = Number(boundary.value);
    const offset = Number(shift.value);
    circle(pred, 57 + offset, 46, Math.max(1, 12 + delta));
    if (preset !== "missed") circle(pred, 37 + Math.round(offset / 2), 63, Math.max(1, 5 + delta));
    if (preset === "false") circle(pred, 72, 67, 5);
    return { gt, pred };
  }

  function components(mask) {
    const seen = new Uint8Array(mask.length);
    const result = [];
    for (let start = 0; start < mask.length; start += 1) {
      if (!mask[start] || seen[start]) continue;
      const stack = [start];
      const pixels = [];
      seen[start] = 1;
      while (stack.length) {
        const i = stack.pop();
        pixels.push(i);
        const x = i % SIZE;
        const y = Math.floor(i / SIZE);
        const neighbors = [i - 1, i + 1, i - SIZE, i + SIZE];
        for (const n of neighbors) {
          if (n < 0 || n >= mask.length || seen[n] || !mask[n]) continue;
          const nx = n % SIZE;
          const ny = Math.floor(n / SIZE);
          if (Math.abs(nx - x) + Math.abs(ny - y) !== 1) continue;
          seen[n] = 1;
          stack.push(n);
        }
      }
      result.push(pixels);
    }
    return result;
  }

  function boundaries(mask) {
    const points = [];
    for (let y = 1; y < SIZE - 1; y += 1) {
      for (let x = 1; x < SIZE - 1; x += 1) {
        const i = y * SIZE + x;
        if (mask[i] && (!mask[i - 1] || !mask[i + 1] || !mask[i - SIZE] || !mask[i + SIZE])) points.push([x, y]);
      }
    }
    return points;
  }

  function hd95(a, b) {
    const pa = boundaries(a);
    const pb = boundaries(b);
    if (!pa.length || !pb.length) return Infinity;
    const directed = (source, target) => source.map(([x, y]) => {
      let best = Infinity;
      for (const [tx, ty] of target) best = Math.min(best, Math.hypot(x - tx, y - ty));
      return best;
    });
    const distances = directed(pa, pb).concat(directed(pb, pa)).sort((x, y) => x - y);
    return distances[Math.floor(.95 * (distances.length - 1))];
  }

  function lesionRecall(gt, pred) {
    const truthObjects = components(gt);
    let found = 0;
    for (const object of truthObjects) if (object.some(i => pred[i])) found += 1;
    return found / truthObjects.length;
  }

  function metrics(gt, pred) {
    let intersection = 0, truth = 0, prediction = 0, fp = 0;
    for (let i = 0; i < gt.length; i += 1) {
      truth += gt[i]; prediction += pred[i];
      if (gt[i] && pred[i]) intersection += 1;
      if (!gt[i] && pred[i]) fp += 1;
    }
    return {
      dice: (2 * intersection) / (truth + prediction),
      iou: intersection / (truth + prediction - intersection),
      recall: lesionRecall(gt, pred), fp, hd: hd95(gt, pred)
    };
  }

  function noise(x, y) {
    const value = Math.sin(x * 12.9898 + y * 78.233) * 43758.5453;
    return value - Math.floor(value);
  }

  function render() {
    const { gt, pred } = makeMasks();
    const offscreen = document.createElement("canvas");
    offscreen.width = SIZE; offscreen.height = SIZE;
    const ox = offscreen.getContext("2d");
    const image = ox.createImageData(SIZE, SIZE);
    for (let y = 0; y < SIZE; y += 1) {
      for (let x = 0; x < SIZE; x += 1) {
        const i = y * SIZE + x;
        const body = ((x - 48) / 39) ** 2 + ((y - 48) / 34) ** 2 < 1;
        const liver = ((x - 53) / 26) ** 2 + ((y - 49) / 19) ** 2 < 1;
        const spine = (x - 48) ** 2 + (y - 69) ** 2 < 7 ** 2;
        let value = body ? 68 : 12;
        if (liver) value = 112;
        if (spine) value = 184;
        if (gt[i]) value -= 30;
        value += (noise(x, y) - .5) * 18;
        const p = i * 4;
        image.data[p] = value; image.data[p + 1] = value + 3; image.data[p + 2] = value + 1; image.data[p + 3] = 255;
        if (gt[i]) { image.data[p] = 190; image.data[p + 1] = 78; image.data[p + 2] = 68; }
        if (pred[i]) { image.data[p + 1] = Math.max(image.data[p + 1], 178); image.data[p + 2] = Math.max(image.data[p + 2], 130); }
        if (gt[i] && pred[i]) { image.data[p] = 185; image.data[p + 1] = 207; image.data[p + 2] = 134; }
      }
    }
    ox.putImageData(image, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(offscreen, 0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "rgba(255,255,255,.72)";
    ctx.font = "11px monospace";
    ctx.fillText("L", 18, canvas.height / 2);
    ctx.fillText("R", canvas.width - 28, canvas.height / 2);
    ctx.fillText("96 × 96 px · slice 64/128", 18, canvas.height - 18);

    const value = metrics(gt, pred);
    document.getElementById("metric-dice").textContent = value.dice.toFixed(2);
    document.getElementById("metric-iou").textContent = value.iou.toFixed(2);
    document.getElementById("metric-recall").textContent = `${Math.round(value.recall * 100)}%`;
    document.getElementById("metric-fp").textContent = String(value.fp);
    document.getElementById("metric-hd").textContent = `${value.hd.toFixed(1)} px`;
    document.getElementById("shift-output").textContent = `${shift.value} px`;
    document.getElementById("boundary-output").textContent = `${Number(boundary.value) > 0 ? "+" : ""}${boundary.value} px`;
  }

  document.getElementById("preset-grid").addEventListener("click", event => {
    const button = event.target.closest("button[data-preset]");
    if (!button) return;
    preset = button.dataset.preset;
    document.querySelectorAll(".preset").forEach(item => item.classList.toggle("active", item === button));
    shift.value = cases[preset].shift;
    boundary.value = cases[preset].boundary;
    document.getElementById("clinical-title").textContent = cases[preset].title;
    document.getElementById("clinical-copy").textContent = cases[preset].copy;
    render();
  });
  shift.addEventListener("input", render);
  boundary.addEventListener("input", render);

  const stepData = [
    ["CHECKPOINT 01", "Measure before modeling.", "Read voxel spacing, orientation, intensity range, class volumes, lesion count, and empty-mask frequency. These properties determine patch size, resampling, loss behavior, and meaningful metrics.", `fingerprint = {\n    "spacing_mm": image.header.get_zooms(),\n    "tumor_fraction": mask.mean(),\n    "lesions": connected_components(mask)\n}`, "label values differ across cases, orientation is mixed, or tiny lesions disappear after resampling."],
    ["CHECKPOINT 02", "Keep one patient in one split.", "Never split 2D slices or patches independently: neighboring samples leak anatomy into validation. Fix patient IDs first, stratify lesion burden if possible, and lock the split before tuning.", `train_ids, val_ids = group_split(\n    patient_ids, seed=2026, val_fraction=0.2\n)\nassert set(train_ids).isdisjoint(val_ids)`, "the same patient, acquisition, or derived crop can occur in more than one split."],
    ["CHECKPOINT 03", "Earn complexity with a baseline.", "Start with a plain U-Net to expose the pipeline. Then run nnU-Net as a strong self-configuring reference. Keep preprocessing and evaluation identical before comparing architectures.", `model = UNet(\n    spatial_dims=3, in_channels=1, out_channels=3,\n    channels=(16, 32, 64, 128, 256)\n)`, "a new architecture is compared with different splits, augmentation, post-processing, or compute budget."],
    ["CHECKPOINT 04", "Slice the aggregate score.", "Report performance by lesion volume, scan site, spacing, contrast, and tumor-empty status. Perturb intensity and spacing only when the change represents a plausible acquisition shift.", `for group in ["tiny", "small", "large"]:\n    report(group, dice, lesion_recall, hd95)`, "good mean Dice coexists with low small-lesion recall or unstable empty-case behavior."],
    ["CHECKPOINT 05", "Show what failed.", "Pair summary distributions with representative best, median, and worst cases. State annotation uncertainty, missing metadata, compute, and every post-processing rule.", `report = {\n    "per_case": metrics, "failures": case_panels,\n    "seed": 2026, "environment": lock_hash\n}`, "only a mean score remains, failed cases cannot be traced, or clinical meaning is inferred without expert review."]
  ];
  document.getElementById("step-list").addEventListener("click", event => {
    const button = event.target.closest("button[data-step]");
    if (!button) return;
    document.querySelectorAll(".step").forEach(item => item.classList.toggle("active", item === button));
    const [kicker, title, copy, code, stop] = stepData[Number(button.dataset.step)];
    document.getElementById("step-detail").innerHTML = `<p class="step-kicker">${kicker}</p><h3>${title}</h3><p>${copy}</p><pre><code>${code}</code></pre><div class="decision"><b>Stop and inspect if</b><span>${stop}</span></div>`;
  });

  document.getElementById("quiz-card").addEventListener("click", event => {
    const button = event.target.closest("button[data-answer]");
    if (!button) return;
    document.querySelectorAll(".quiz-card button").forEach(item => item.classList.toggle("selected", item === button));
    const feedback = document.getElementById("quiz-feedback");
    if (button.dataset.answer === "c") feedback.textContent = "Correct. Decision depends on intended use, lesion cost, boundary needs, and expert review. Metrics frame evidence; they do not choose deployment.";
    else feedback.textContent = "Not yet. A single preferred metric cannot settle clinical suitability without the intended use and error costs.";
  });

  render();
})();
