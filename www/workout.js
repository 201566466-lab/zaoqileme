/* ===================================================================
 * 运动检测模块 —— 用 MediaPipe Pose 通过相机识别俯卧撑/深蹲并计数
 * 依赖：mediapipe/vision_global.js（全局挂 window.PoseLandmarker 等）
 * 用法：WorkoutTask.start({...})
 * =================================================================== */
(function () {
  'use strict';

  /* MediaPipe Pose 关键点索引 */
  const P = {
    L_SHOULDER: 11, R_SHOULDER: 12,
    L_ELBOW: 13, R_ELBOW: 14,
    L_WRIST: 15, R_WRIST: 16,
    L_HIP: 23, R_HIP: 24,
    L_KNEE: 25, R_KNEE: 26,
    L_ANKLE: 27, R_ANKLE: 28
  };

  /* 计算夹角（b 为顶点），返回 0~180 度 */
  function angleAt(a, b, c) {
    if (!a || !b || !c) return 180;
    const abx = a.x - b.x, aby = a.y - b.y;
    const cbx = c.x - b.x, cby = c.y - b.y;
    const dot = abx * cbx + aby * cby;
    const ma = Math.hypot(abx, aby), mc = Math.hypot(cbx, cby);
    if (ma < 1e-6 || mc < 1e-6) return 180;
    return Math.acos(Math.max(-1, Math.min(1, dot / (ma * mc)))) * 180 / Math.PI;
  }

  /* 取身体左右两侧的平均角度，更稳 */
  function bodyAngle(lm, side) {
    if (!lm || !lm.length) return null;
    if (side === 'pushup') {
      const l = angleAt(lm[P.L_SHOULDER], lm[P.L_ELBOW], lm[P.L_WRIST]);
      const r = angleAt(lm[P.R_SHOULDER], lm[P.R_ELBOW], lm[P.R_WRIST]);
      return (l + r) / 2;
    } else if (side === 'squat') {
      const l = angleAt(lm[P.L_HIP], lm[P.L_KNEE], lm[P.L_ANKLE]);
      const r = angleAt(lm[P.R_HIP], lm[P.R_KNEE], lm[P.R_ANKLE]);
      return (l + r) / 2;
    }
    return null;
  }

  /* 动作状态机：撑起 -> 下压 -> 撑起 = 记一次
   * 用迟滞阈值 + 停留确认，避免抖动误判 */
  function RepCounter(type, target) {
    this.type = type;
    this.target = target;
    this.count = 0;
    this.phase = 'up';           // 'up'（撑起/站直）或 'down'（下压/蹲下）
    this.downAngle = type === 'pushup' ? 100 : 105;   // 小于此角度算下压到位
    this.upAngle = type === 'pushup' ? 145 : 155;     // 大于此角度算撑起到位
    this.lastRepTime = 0;
    this.downFrames = 0;         // 连续处于下方帧数
    this.upFrames = 0;           // 连续处于上方帧数
    this.needFrames = 2;         // 连续 N 帧确认，抗抖动
  }
  RepCounter.prototype.feed = function (angle, now) {
    if (angle == null || isNaN(angle)) return false;
    let gained = false;
    if (this.phase === 'up') {
      // 等待下压到位（连续 needFrames 帧低于下压阈值）
      if (angle < this.downAngle) {
        this.downFrames++;
        this.upFrames = 0;
        if (this.downFrames >= this.needFrames) {
          this.phase = 'down';
          this.downFrames = 0;
        }
      } else {
        this.downFrames = 0;
      }
    } else {
      // 等待撑起到位（连续 needFrames 帧高于撑起阈值）
      if (angle > this.upAngle) {
        this.upFrames++;
        this.downFrames = 0;
        if (this.upFrames >= this.needFrames) {
          this.phase = 'up';
          this.upFrames = 0;
          if (now - this.lastRepTime > 500) {  // 防抖：两次间隔至少 500ms
            this.count++;
            this.lastRepTime = now;
            gained = true;
          }
        }
      } else {
        this.upFrames = 0;
      }
    }
    return gained;
  };
  RepCounter.prototype.progress = function () {
    return Math.min(100, Math.round(this.count / this.target * 100));
  };

  /* ---------------- 内部状态 ---------------- */
  let overlay = null, video = null, canvas = null, ctx = null;
  let stream = null, landmarker = null, rafId = null;
  let counter = null, opts = null, running = false;
  let hintTimer = null;

  const CONNECTIONS = [
    [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
    [11, 23], [12, 24], [23, 24],
    [23, 25], [25, 27], [24, 26], [26, 28]
  ];

  function ensureOverlay() {
    if (overlay) return overlay;
    overlay = document.createElement('div');
    overlay.id = 'workoutOverlay';
    overlay.style.cssText = 'position:absolute;inset:0;z-index:90;background:#0d1030;display:none;flex-direction:column;color:#fff';
    overlay.innerHTML = `
      <div style="padding:calc(14px + env(safe-area-inset-top)) 18px 10px;display:flex;align-items:center;justify-content:space-between">
        <div>
          <div id="woTitle" style="font-size:17px;font-weight:750">俯卧撑挑战</div>
          <div id="woSub" style="font-size:11px;opacity:.65;margin-top:2px">做满 25 个才能打卡</div>
        </div>
        <button id="woClose" style="width:34px;height:34px;border-radius:50%;border:none;background:rgba(255,255,255,.15);color:#fff;font-size:18px;cursor:pointer">×</button>
      </div>
      <div style="position:relative;flex:1;overflow:hidden;background:#0d1030">
        <video id="woVideo" playsinline muted autoplay style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover;transform:scaleX(-1)"></video>
        <canvas id="woCanvas" style="position:absolute;inset:0;width:100%;height:100%"></canvas>
        <div id="woNoPerson" style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);text-align:center;font-size:13px;opacity:.85;display:none">
          <div style="font-size:36px;margin-bottom:8px">🙈</div>
          <div id="woNoPersonText">没看到人，请让自己完整入镜</div>
        </div>
        <div style="position:absolute;left:0;right:0;bottom:0;padding:40px 18px 18px;background:linear-gradient(transparent,rgba(13,16,48,.85))">
          <div style="display:flex;align-items:flex-end;justify-content:space-between;margin-bottom:10px">
            <div><span id="woCount" style="font-size:44px;font-weight:800;line-height:1">0</span><span id="woTarget" style="font-size:18px;opacity:.6"> / 25</span></div>
            <div id="woAngle" style="font-size:11px;opacity:.6;font-variant-numeric:tabular-nums">角度 --°</div>
          </div>
          <div style="height:8px;background:rgba(255,255,255,.15);border-radius:4px;overflow:hidden">
            <div id="woBar" style="height:100%;width:0%;background:linear-gradient(90deg,#5B7FFF,#A855F7);border-radius:4px;transition:width .2s"></div>
          </div>
          <div id="woHint" style="font-size:12px;opacity:.8;margin-top:12px;text-align:center">把手臂露出来，侧身对着手机更容易识别</div>
        </div>
      </div>
    `;
    const app = document.getElementById('app');
    if (!app) throw new Error('找不到 #app 容器');
    app.appendChild(overlay);
    video = document.getElementById('woVideo');
    canvas = document.getElementById('woCanvas');
    ctx = canvas.getContext('2d');
    document.getElementById('woClose').addEventListener('click', () => cancel());
    return overlay;
  }

  function drawSkeleton(lm) {
    if (!ctx || !canvas) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!lm || !lm.length) return;
    const pts = lm[0];
    // 连线
    ctx.strokeStyle = 'rgba(123,180,255,.9)';
    ctx.lineWidth = 3;
    CONNECTIONS.forEach(([a, b]) => {
      if (!pts[a] || !pts[b]) return;
      ctx.beginPath();
      ctx.moveTo(pts[a].x * canvas.width, pts[a].y * canvas.height);
      ctx.lineTo(pts[b].x * canvas.width, pts[b].y * canvas.height);
      ctx.stroke();
    });
    // 关键点（重点部位高亮）
    const key = [P.L_SHOULDER, P.R_SHOULDER, P.L_ELBOW, P.R_ELBOW, P.L_WRIST, P.R_WRIST];
    pts.forEach((p, i) => {
      const isKey = key.includes(i);
      ctx.beginPath();
      ctx.arc(p.x * canvas.width, p.y * canvas.height, isKey ? 6 : 3, 0, Math.PI * 2);
      ctx.fillStyle = isKey ? '#FFB347' : 'rgba(255,255,255,.8)';
      ctx.fill();
    });
  }

  function loop() {
    if (!running) return;
    rafId = requestAnimationFrame(loop);
    if (!landmarker || video.readyState < 2) return;
    try {
      const now = performance.now();
      const res = landmarker.detectForVideo(video, now);
      const hasPerson = res && res.landmarks && res.landmarks.length > 0;
      document.getElementById('woNoPerson').style.display = hasPerson ? 'none' : 'block';
      if (!hasPerson) { document.getElementById('woAngle').textContent = '角度 --°'; return; }
      const lm = res.landmarks;
      drawSkeleton(lm);
      const angle = bodyAngle(lm[0], opts.type);
      document.getElementById('woAngle').textContent = '角度 ' + Math.round(angle) + '°';
      const gained = counter.feed(angle, now);
      document.getElementById('woCount').textContent = counter.count;
      document.getElementById('woBar').style.width = counter.progress() + '%';
      if (gained) {
        // 每次计数给个视觉反馈
        const cnt = document.getElementById('woCount');
        cnt.style.transform = 'scale(1.25)';
        cnt.style.color = '#FFB347';
        setTimeout(() => { cnt.style.transform = 'scale(1)'; cnt.style.color = '#fff'; }, 180);
      }
      if (counter.count >= opts.target) {
        finish();
      }
    } catch (e) {
      console.error('检测帧出错:', e);
    }
  }

  async function initLandmarker() {
    if (landmarker) return landmarker;
    if (!window.FilesetResolver || !window.PoseLandmarker) {
      throw new Error('MediaPipe 未加载');
    }
    const vision = await window.FilesetResolver.forVisionTasks('mediapipe/wasm');
    landmarker = await window.PoseLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: 'mediapipe/model/pose_landmarker_lite.task',
        delegate: 'CPU'
      },
      runningMode: 'VIDEO',
      numPoses: 1,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5
    });
    return landmarker;
  }

  function finish() {
    running = false;
    cancelAnimationFrame(rafId);
    cleanup();
    if (opts.onComplete) opts.onComplete(counter.count);
  }

  function cancel() {
    running = false;
    cancelAnimationFrame(rafId);
    cleanup();
    if (opts.onCancel) opts.onCancel();
  }

  function cleanup() {
    if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
    if (video) video.srcObject = null;
    if (overlay) overlay.style.display = 'none';
    clearTimeout(hintTimer);
  }

  /* ---------------- 对外接口 ---------------- */
  const WorkoutTask = {
    start: async function (options) {
      opts = Object.assign({
        type: 'pushup',        // 'pushup' 或 'squat'
        target: 25,
        title: '俯卧撑挑战',
        subtitle: '做满 25 个才能打卡',
        noPersonText: '没看到人，请让自己完整入镜',
        hint: '把手臂露出来，侧身对着手机更容易识别',
        onComplete: null,
        onCancel: null,
        onError: null
      }, options || {});

      try {
        ensureOverlay();
        document.getElementById('woTitle').textContent = opts.title;
        document.getElementById('woSub').textContent = opts.subtitle;
        document.getElementById('woTarget').textContent = ' / ' + opts.target;
        document.getElementById('woNoPersonText').textContent = opts.noPersonText;
        document.getElementById('woHint').textContent = opts.hint;
        overlay.style.display = 'flex';

        // 初始化模型（首次较慢，显示提示）
        document.getElementById('woHint').textContent = '正在加载识别模型…';
        await initLandmarker();

        // 打开相机
        document.getElementById('woHint').textContent = '正在打开相机…';
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
          audio: false
        });
        video.srcObject = stream;
        await new Promise((resolve, reject) => {
          video.onloadedmetadata = () => video.play().then(resolve).catch(reject);
          setTimeout(() => reject(new Error('相机启动超时')), 8000);
        });

        // 让 canvas 尺寸匹配视频
        canvas.width = video.videoWidth || 640;
        canvas.height = video.videoHeight || 480;

        counter = new RepCounter(opts.type, opts.target);
        document.getElementById('woHint').textContent = opts.hint;
        running = true;
        loop();
      } catch (e) {
        console.error('运动检测启动失败:', e);
        cleanup();
        if (opts.onError) opts.onError(e.message || String(e));
      }
    },
    stop: function () { if (running) cancel(); },
    /* 暴露给测试 */
    _test: { angleAt, bodyAngle, RepCounter }
  };

  window.WorkoutTask = WorkoutTask;
})();
