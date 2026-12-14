// Paired files share a time axis. Keep all labels outside the video frames.
(() => {
  const cases = [
    { id: 'rs03', task: 'SyncLift', suite: 'robosuite', seed: 'Seed 92210',
      methods: ["RoboMonkey","CoWAM"], protocol: 'Closed-loop control · controlled pools',
      caption: "RoboMonkey loses the blue handle. CoWAM keeps both handles engaged and the pot level as it clears the tabletop.", timing: "Terminal frames held after RoboMonkey 6.80 s / CoWAM 5.25 s" },
    { id: 'rt01', task: 'Lift Pot', suite: 'RoboTwin', seed: 'Seed 883111',
      methods: ["Policy Top-1","CoWAM"], protocol: 'Fixed-pool replay · same decision state',
      caption: "The two executions share the approach. At 10.60 s the actions diverge. The pot stays on the table with Policy Top-1, while the CoWAM choice lifts it clear.", timing: "Terminal frames held after Policy Top-1 14.44 s / CoWAM 13.76 s" },
    { id: 'rf01', task: 'CameraAlignment', suite: 'RoboFactory', seed: 'Seed 271023',
      methods: ["Utility Ranking","CoWAM"], protocol: 'Three arms · standard execution',
      caption: "Two arms position the camera. Direct utility ranking leaves the red target on the table; CoWAM retains the nominal action and the third arm raises the target.", timing: "Top: full scene. Bottom: matched close-ups." },
    { id: 'rs05', task: 'SyncCarry', suite: 'robosuite', seed: 'Seed 92189',
      methods: ["Scalar+Gate","CoWAM"], protocol: 'Closed-loop control · controlled pools',
      caption: "The difference appears during transport. The pot tips as Scalar+Gate loses support on one side. CoWAM carries it to the destination with both arms.", timing: "Terminal frames held after Scalar+Gate 8.40 s / CoWAM 6.20 s" },
    { id: 'rs01', task: 'AlignedInsert', suite: 'robosuite', seed: 'Seed 92174',
      methods: ["Policy Top-1","CoWAM"], protocol: 'Closed-loop control · mixed proposal pools',
      caption: "Watch the tip of the green peg. The first proposal misses as the plate rotates. CoWAM keeps the opening aligned for insertion.", timing: "Terminal frames held after Policy Top-1 6.00 s / CoWAM 5.05 s" },
    { id: 'rf03', task: 'TakePhoto', suite: 'RoboFactory', seed: 'Seed 271001',
      methods: ["CoWAM"], protocol: 'Four arms · standard execution',
      caption: "Two arms hold the camera, a third raises the target, and a fourth approaches the shutter. CoWAM selects an alternative joint action during the final alignment." },
    { id: 'rt02', task: 'Place Can in Basket', suite: 'RoboTwin', seed: 'Seed 124302',
      methods: ["CoWAM"], protocol: 'Fixed-pool replay · nominal retained',
      caption: "One arm deposits the can and the other lifts the basket. At the final decision, CoWAM keeps the original proposal." },
    { id: 'rt03', task: 'Pick Dual Bottles', suite: 'RoboTwin', seed: 'Seed 884005',
      methods: ["CoWAM"], protocol: 'Fixed-pool replay · selected continuation',
      caption: "The arms grasp separate bottles. The selected continuation keeps both objects off the table." },
    { id: 'rs02', task: 'SyncLift', suite: 'robosuite', seed: 'Seed 92193',
      methods: ["Policy Top-1","CoWAM"], protocol: 'Closed-loop control · controlled pools',
      caption: "Policy Top-1 releases one side during the lift. CoWAM maintains contact at both handles.", timing: "Terminal frames held after Policy Top-1 6.80 s / CoWAM 5.10 s" },
    { id: 'rs04', task: 'SyncCarry', suite: 'robosuite', seed: 'Seed 92217',
      methods: ["Rank","CoWAM"], protocol: 'Closed-loop control · mixed proposal pools',
      caption: "One gripper separates from its handle during the baseline carry. The two arms maintain a level grasp under CoWAM.", timing: "Terminal frames held after Rank 8.40 s / CoWAM 5.25 s" },
    { id: 'rt04', task: 'Stack Two Bowls', suite: 'RoboTwin', seed: 'Seed 2',
      methods: ["Task reference"], protocol: 'RoboTwin reference execution',
      caption: "One arm moves the receiving bowl to the center. The other lowers the second bowl into it." },
    { id: 'rt05', task: 'Stack Three Bowls', suite: 'RoboTwin', seed: 'Seed 5',
      methods: ["Task reference"], protocol: 'RoboTwin reference execution',
      caption: "The arms build a single stack from three separate bowls. The overhead view shows the rims nesting in sequence." },
    { id: 'rt06', task: 'Put Bottles in Dustbin', suite: 'RoboTwin', seed: 'Seed 0',
      methods: ["Task reference"], protocol: 'RoboTwin dataset trajectory',
      caption: "The two arms transfer three bottles into the bin. The oblique view follows the handoff and each release." },
    { id: 'rt07', task: 'Scan Object', suite: 'RoboTwin', seed: 'Seed 5',
      methods: ["Task reference"], protocol: 'RoboTwin reference execution',
      caption: "One gripper presents the object while the other aims the scanner at its face." },
    { id: 'rt08', task: 'Hang Mug', suite: 'RoboTwin', seed: 'Seed 3',
      methods: ["Task reference"], protocol: 'RoboTwin reference execution',
      caption: "The arms transfer the mug and align its handle with the rack. The final view shows the mug suspended after release." }
  ];
  const root = document.querySelector('#cases');
  const tabs = root.querySelector('.reel-tabs');
  const list = root.querySelector('.reel-list');
  const picker = root.querySelector('select');
  const header = root.querySelector('.reel-labels');
  const video = root.querySelector('video');
  const caption = root.querySelector('figcaption');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const saveData = navigator.connection?.saveData;
  let active, visible = false;

  function start(userAction) {
    const src = 'static/video/' + active.id + '.mp4';
    if (video.getAttribute('src') !== src) {
      video.preload = saveData ? 'none' : 'metadata';
      video.src = src;
      if (userAction || (!saveData && !reduced.matches)) {
        video.play().catch(() => {}); // The browser may require the native play button.
      }
    } else if (userAction) {
      video.currentTime = 0;
      video.play().catch(() => {});
    }
  }

  function choose(item, userAction) {
    active = item;
    picker.value = item.id;
    for (const b of list.querySelectorAll('button')) {
      b.setAttribute('aria-pressed', b.dataset.id === item.id);
    }
    header.replaceChildren(...item.methods.map(name => {
      const label = document.createElement('span');
      label.textContent = name;
      if (name === 'CoWAM') label.className = 'ours';
      if (name === 'Task reference') label.className = 'reference';
      return label;
    }));
    video.setAttribute('aria-label', item.task + ': ' + item.methods.join(' versus '));
    video.classList.toggle('single', item.methods.length === 1);
    video.classList.toggle('wide', item.suite === 'RoboFactory');
    caption.querySelector('h3').textContent = item.task;
    caption.querySelector('span').textContent = item.protocol;
    caption.querySelector('p').textContent = item.caption;
    caption.querySelector('small').textContent = [item.seed, item.timing].filter(Boolean).join(' · ');
    if (userAction) {
      // A longer menu or a new aspect ratio can put the selected clip below the fold.
      const rect = video.getBoundingClientRect();
      if (rect.top < 96 || rect.bottom > innerHeight - 36) {
        video.scrollIntoView({block: 'center', behavior: 'instant'});
      }
    }
    if (visible || userAction) start(userAction);
  }

  function selectSuite(suite, userAction) {
    for (const b of tabs.children) b.setAttribute('aria-pressed', b.textContent === suite);
    const entries = cases.filter(r => r.suite === suite);
    list.replaceChildren();
    picker.replaceChildren();
    let references;
    for (const item of entries) {
      const reference = item.methods[0] === 'Task reference';
      if (reference && !references) {
        const title = document.createElement('h4');
        title.textContent = 'Task references';
        list.append(title);
        references = document.createElement('optgroup');
        references.label = title.textContent;
        picker.append(references);
      }
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.id = item.id;
      button.textContent = item.task;
      const paired = item.methods.length > 1;
      const detail = paired ? 'vs. ' + item.methods[0] : 'CoWAM';
      if (!reference) {
        const sub = document.createElement('small');
        sub.textContent = detail;
        button.append(sub);
      }
      button.addEventListener('click', () => choose(item, true));
      list.append(button);
      (reference ? references : picker).append(new Option(
        reference ? item.task : item.task + ' · ' + detail, item.id));
    }
    choose(entries[0], userAction);
  }
  picker.addEventListener('change', () => choose(cases.find(r => r.id === picker.value), true));
  for (const suite of new Set(cases.map(r => r.suite))) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = suite;
    button.addEventListener('click', () => selectSuite(suite, true));
    tabs.append(button);
  }
  selectSuite(cases[0].suite, false);
  new IntersectionObserver(() => {
    // A queued notification may predate a selection and its scroll adjustment.
    const rect = video.getBoundingClientRect();
    const onScreen = Math.min(rect.bottom, innerHeight) - Math.max(rect.top, 0);
    visible = onScreen >= Math.min(rect.height, innerHeight) * .25;
    if (visible) start(false);
    else if (!document.fullscreenElement && !video.webkitDisplayingFullscreen) video.pause();
  }, {threshold: [0, .25]}).observe(video);
})();
