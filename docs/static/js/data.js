// All quantitative metrics below are copied verbatim from the CoWAM manuscript.
window.COWAM_DATA = {
  // Interactive hero contract scenarios (faithful examples from Sections 3.4, 4.2, and 4.4)
  heroScenarios: [
    {
      id: 'lift',
      tab: 'Lift Pot',
      title: 'RoboTwin · Lift Pot (Bimanual)',
      context: 'Active phase: Dual-handle lift',
      nominal: {
        name: 'Nominal (i = 0)',
        badge: 'Vetoed',
        badgeCls: 'fail',
        checks: [
          ['Synchronization', 'FAIL · tilt', false],
          ['Role compat.', 'PASS', true],
          ['Collision', 'PASS', true],
          ['Pred. progress', '+0.41 (false)', true]
        ]
      },
      alt: {
        name: 'Candidate (i = 3)',
        badge: 'Selected',
        badgeCls: 'win',
        checks: [
          ['Synchronization', 'PASS · level', true],
          ['Role compat.', 'PASS', true],
          ['Collision', 'PASS', true],
          ['Risk bound R⁺', '0.07 ≤ 0.20', true]
        ]
      },
      decision: 'OVERRIDE → i = 3',
      decisionCls: '',
      summary: 'High predicted progress cannot bypass an active synchronization veto; CoWAM switches to the synchronized alternative.'
    },
    {
      id: 'piper',
      tab: '4-Arm PiPER',
      title: 'Physical 4-Arm PiPER · Fruit Sorting',
      context: '28-DoF joint chunk · K = 8 (π₀.₅ + UniWAM)',
      nominal: {
        name: 'Nominal (i = 0)',
        badge: 'Vetoed',
        badgeCls: 'fail',
        checks: [
          ['Synchronization', 'PASS', true],
          ['Role compat.', 'FAIL · clash', false],
          ['Collision', 'FAIL · wrist', false],
          ['Risk bound R⁺', '0.46 > 0.20', false]
        ]
      },
      alt: {
        name: 'Candidate (i = 5)',
        badge: 'Selected',
        badgeCls: 'win',
        checks: [
          ['Synchronization', 'PASS', true],
          ['Role compat.', 'PASS · 4-way', true],
          ['Collision', 'PASS · clear', true],
          ['Risk bound R⁺', '0.11 ≤ 0.20', true]
        ]
      },
      decision: 'OVERRIDE → i = 5',
      decisionCls: '',
      summary: 'Across 400 four-arm trials, CoWAM cuts violation rate from 23% to 13% and raises success from 50% to 61%.'
    },
    {
      id: 'delay',
      tab: 'Safe Preserve',
      title: 'Matched-Negative & Delay Guard',
      context: 'Nominal admissible · margin check Sᵢ − S₀ ≥ τₘ',
      nominal: {
        name: 'Nominal (i = 0)',
        badge: 'Kept',
        badgeCls: 'win',
        checks: [
          ['Contracts g₀', 'PASS · all', true],
          ['Risk bound R₀⁺', '0.09 ≤ 0.20', true],
          ['Utility U₀⁻', '0.78', true],
          ['Override?', 'No · valid', true]
        ]
      },
      alt: {
        name: 'Best Alt (i = 2)',
        badge: 'Rejected',
        badgeCls: 'pass',
        checks: [
          ['Contracts g₂', 'PASS', true],
          ['Risk bound R₂⁺', '0.14 ≤ 0.20', true],
          ['Margin S₂−S₀', '0.04 < 0.12', false],
          ['Gate verdict', 'Low margin', false]
        ]
      },
      decision: 'PRESERVE → i = 0',
      decisionCls: 'preserve',
      summary: 'When the nominal action is already valid and no alternative clears the margin gate, CoWAM preserves it (97.2% negative preservation).'
    }
  ],

  // Table 1: Coordination-valid intervention (150 positive opportunities, 180 matched negatives)
  eventChart: {
    methods: ['Policy\nTop-1', 'Future-\nCons.', 'Static\nGate', 'Select.\nCtrl.', 'Contract\nonly', 'RGB-D\nSelect.', 'CoWAM'],
    fullNames: ['Policy Top-1', 'Future-Consensus', 'Static collision gate', 'Selective Control', 'Contract-only', 'RGB-D selector', 'CoWAM (Ours)'],
    valid: [61.3, 67.3, 64.0, 74.7, 76.7, 84.0, 93.3],
    falseRate: [0.0, 62.2, 21.7, 10.0, 11.1, 5.6, 2.8],
    harmRate: [0.0, 8.9, 4.4, 1.1, 1.7, 1.1, 0.6],
    validCount: ['92/150', '101/150', '96/150', '112/150', '115/150', '126/150', '140/150'],
    falseCount: ['0/180', '112/180', '39/180', '18/180', '20/180', '10/180', '5/180'],
    harmCount: ['0/180', '16/180', '8/180', '2/180', '3/180', '2/180', '1/180']
  },
  eventTable: {
    cols: ['Selector', 'Evidence', 'Valid (n/150)', 'Valid (%)', 'False (%)', 'Harm (%)'],
    better: [null, null, null, 'max', 'min', 'min'],
    digits: [null, null, null, 1, 1, 1],
    rows: [
      ['Policy Top-1', 'Proposer order', '92/150', 61.3, 0.0, 0.0],
      ['Future-Consensus', 'Predicted futures', '101/150', 67.3, 62.2, 8.9],
      ['Static collision gate', 'Geometry + future', '96/150', 64.0, 21.7, 4.4],
      ['RGB-D selector', 'RGB-D + future', '126/150', 84.0, 5.6, 1.1],
      ['Selective Control', 'Partial contract', '112/150', 74.7, 10.0, 1.1],
      ['Contract-only', 'Typed contract', '115/150', 76.7, 11.1, 1.7, 'sep'],
      ['Scalar verifier', 'Contract + scalar', '104/150', 69.3, 17.2, 2.8],
      ['CoWAM (Ours)', 'Contract + event + future', '140/150', 93.3, 2.8, 0.6, 'ours'],
      ['Oracle Upper Bound', 'Simulator outcome', '150/150', 100.0, 0.0, 0.0, 'sep']
    ],
    note: 'Valid selection uses 150 oracle-confirmed opportunities; false and harmful intervention use 180 matched contract-valid negatives. CoWAM vs. Contract-only: 27:2 discordant pairs (p = 1.6×10⁻⁶). Oracle and Policy Top-1 are non-intervening/offline references.'
  },
  eventFamilies: {
    cols: ['Event Family', 'Coordination Obligation', 'Opp.', 'Policy', 'Contract', 'CoWAM', 'False', 'Harm'],
    better: [null, null, null, null, null, 'max', null, null],
    digits: [null, null, 0, 0, 0, 0, null, null],
    rows: [
      ['Synchronization', 'Contacts and releases remain temporally compatible', 50, 31, 39, 47, '2/60', '0/60'],
      ['Role compatibility', 'Arms retain task-consistent object and support roles', 50, 30, 37, 46, '2/60', '0/60'],
      ['Collision convergence', 'Inter-arm motion avoids convergence toward unsafe contact', 50, 31, 39, 47, '1/60', '1/60'],
      ['Total', 'All active coordination contracts', 150, 92, 115, 140, '5/180', '1/180', 'ours']
    ],
    note: 'Valid-selection recall is balanced at 92–94% across all three orthogonal contract families (47/50, 46/50, and 47/50).'
  },

  // Table 2: Natural closed-loop performance (240 paired episodes, 30 seeds per task)
  naturalAgg: {
    cols: ['Method', 'Success (n/240)', 'Succ. (%)', 'Valid (%)', 'False (%)', 'Harm (%)'],
    better: [null, null, 'max', 'max', 'min', 'min'],
    digits: [null, null, 1, 1, 1, 1],
    rows: [
      ['Policy Top-1', '96/240', 40.0, 80.8, 0.0, 0.0],
      ['Future-Consensus', '111/240', 46.3, 84.6, 42.9, 5.4],
      ['RGB-D selector', '120/240', 50.0, 87.9, 9.6, 2.1],
      ['Selective Control', '128/240', 53.3, 90.0, 5.8, 0.8],
      ['CoWAM (Ours)', '151/240', 62.9, 95.4, 3.3, 0.4, 'ours'],
      ['Same-Pool Oracle', '176/240', 73.3, 100.0, 0.0, 0.0, 'sep']
    ],
    note: 'Paired discordance for CoWAM vs. Selective Control: 32 wins vs. 9 losses (exact McNemar p = 4.3×10⁻⁴), recovering 68.8% of the gap between Policy Top-1 and the same-pool oracle.'
  },
  naturalTasks: [
    { task: 'Lift Pot', selective: 19, cowam: 22, oracle: 24 },
    { task: 'Pick Dual Bottles', selective: 18, cowam: 21, oracle: 23 },
    { task: 'Stack Two Bowls', selective: 17, cowam: 20, oracle: 23 },
    { task: 'Place Can in Basket', selective: 16, cowam: 19, oracle: 22 },
    { task: 'Put Bottles in Dustbin', selective: 14, cowam: 18, oracle: 21 },
    { task: 'Stack Three Bowls', selective: 13, cowam: 17, oracle: 20 },
    { task: 'Scan Object', selective: 17, cowam: 18, oracle: 22 },
    { task: 'Hang Mug', selective: 14, cowam: 16, oracle: 21 }
  ],

  // Table 3: Physical dual-arm (640) and four-arm (400) PiPER execution (1,040 total)
  physicalCharts: {
    regimes: ['Dual-Arm (640 eps.)', 'Four-Arm (400 eps.)'],
    methods: [
      { name: 'Policy Top-1', key: 'fc', sr: [48.75, 37.00], vr: [23.13, 31.00] },
      { name: 'Contract-only', key: 'con', sr: [57.50, 46.00], vr: [11.88, 20.00] },
      { name: 'Selective Control', key: 'sel', sr: [61.88, 50.00], vr: [15.00, 23.00] },
      { name: 'CoWAM (Ours)', key: 'ours', sr: [73.75, 61.00], vr: [5.00, 13.00] }
    ]
  },
  physicalTable: {
    cols: ['Method', 'Stacking Succ.', 'Stacking Viol.', 'Sorting Succ.', 'Sorting Viol.', 'Overall SR (%)', 'Overall VR (%)'],
    better: [null, null, null, null, null, null, null],
    digits: [null, null, null, null, null, 2, 2],
    rows: [
      ['Dual-arm PiPER · 80 episodes/task · 14-DoF joint action (640 total)', '', '', '', '', '', '', 'group'],
      ['Policy Top-1', '35/80', '21/80', '43/80', '16/80', 48.75, 23.13],
      ['Contract-only', '43/80', '11/80', '49/80', '8/80', 57.50, 11.88],
      ['Selective Control', '46/80', '13/80', '53/80', '11/80', 61.88, 15.00],
      ['CoWAM (Ours)', '55/80', '5/80', '63/80', '3/80', 73.75, 5.00, 'ours'],
      ['Four-arm PiPER · 50 episodes/task · 28-DoF joint action (400 total)', '', '', '', '', '', '', 'group'],
      ['Policy Top-1', '16/50 (32%)', '17/50 (34%)', '21/50 (42%)', '14/50 (28%)', 37.00, 31.00],
      ['Contract-only', '21/50 (42%)', '11/50 (22%)', '25/50 (50%)', '9/50 (18%)', 46.00, 20.00],
      ['Selective Control', '23/50 (46%)', '12/50 (24%)', '27/50 (54%)', '11/50 (22%)', 50.00, 23.00],
      ['CoWAM (Ours)', '28/50 (56%)', '7/50 (14%)', '33/50 (66%)', '6/50 (12%)', 61.00, 13.00, 'ours']
    ],
    note: 'All four selectors share identical frozen fine-tuned π₀.₅ joint-action proposals (K = 8) and action-conditioned UniWAM predicted futures. Success (SR) and coordination violation (VR) are counted separately per episode.'
  },

  // Table 7: Closed-loop comparison with recent methods on robosuite (150 paired episodes/method)
  robosuiteChart: {
    tasks: ['SyncLift', 'SyncCarry', 'AlignedInsert', 'Overall'],
    series: [
      { name: 'Policy Top-1', key: 'fc', values: [36.0, 16.0, 18.0, 23.3], viol: 76.0, harm: 0.0, ovr: 0.0 },
      { name: 'WAV', key: 'rgbd', values: [54.0, 2.0, 2.0, 19.3], viol: 61.3, harm: 16.0, ovr: 84.8 },
      { name: 'FWM', key: 'con', values: [66.0, 48.0, 34.0, 49.3], viol: 47.3, harm: 12.0, ovr: 87.2 },
      { name: 'FIDeL', key: 'oracle', values: [54.0, 60.0, 40.0, 51.3], viol: 44.0, harm: 3.3, ovr: 41.1 },
      { name: 'PPGuide', key: 'sel', values: [86.0, 60.0, 46.0, 64.0], viol: 34.0, harm: 5.3, ovr: 87.9 },
      { name: 'CoWAM (Ours)', key: 'ours', values: [82.0, 82.0, 54.0, 72.7], viol: 27.3, harm: 1.3, ovr: 22.0 }
    ]
  },
  robosuiteTable: {
    cols: ['Method', 'Lift (%)', 'Carry (%)', 'Insert (%)', 'Overall ↑', 'Viol. ↓', 'Harm ↓', 'Override ↓'],
    better: [null, 'max', 'max', 'max', 'max', 'min', 'min', 'min'],
    digits: [null, 1, 1, 1, 1, 1, 1, 1],
    rows: [
      ['Policy Top-1', 36.0, 16.0, 18.0, 23.3, 76.0, 0.0, 0.0],
      ['WAV (Liu et al.)', 54.0, 2.0, 2.0, 19.3, 61.3, 16.0, 84.8],
      ['FWM (An et al.)', 66.0, 48.0, 34.0, 49.3, 47.3, 12.0, 87.2],
      ['FIDeL (Rolland et al.)', 54.0, 60.0, 40.0, 51.3, 44.0, 3.3, 41.1],
      ['PPGuide (Wang et al.)', 86.0, 60.0, 46.0, 64.0, 34.0, 5.3, 87.9],
      ['CoWAM (Ours)', 82.0, 82.0, 54.0, 72.7, 27.3, 1.3, 22.0, 'ours']
    ],
    note: '50 unseen test seeds per task (150 paired closed-loop episodes/method) on multimodal bimanual robosuite (MuJoCo) tasks with identical frozen proposer (K = 8) and 3-member WAM. CoWAM runs at 3.28 ms/decision on CPU and cuts harm and override rate fourfold vs. PPGuide.'
  },

  // Table 5a: Candidate-count scaling (80 independent states per K)
  scalingChart: {
    k: ['K = 4', 'K = 8', 'K = 16', 'K = 32'],
    opp: [28, 32, 36, 40],
    cowamRescue: [92.9, 93.8, 94.4, 95.0],
    cowamFalse: [5.0, 5.0, 6.3, 6.3],
    fcFalse: [42.5, 47.5, 52.5, 53.8]
  },

  // Table 6: Multi-arm RoboFactory confirmation (320 conditional decisions, 17,280 six-step branches)
  robofactoryTable: {
    cols: ['Task (Arms)', 'Delay', 'Rank Non-Ben. / 80', 'CoWAM Non-Ben. / 80', 'Rank Progress', 'CoWAM Progress'],
    better: [null, null, 'min', 'min', 'max', 'max'],
    digits: [null, 0, 0, 0, 4, 4],
    rows: [
      ['CameraAlignment (3 arms)', 0, 32, 15, 0.3114, 0.3082],
      ['CameraAlignment (3 arms)', 2, 39, 24, 0.2996, 0.3016, 'ours'],
      ['TakePhoto (4 arms)', 0, 24, 19, 0.2676, 0.2604],
      ['TakePhoto (4 arms)', 2, 27, 13, 0.1932, 0.1947, 'ours']
    ],
    note: 'Same unchanged conjunctive gate with a role-aware state adapter fitted in 23 s on CPU. Under 2-step single-arm delay, CoWAM cuts non-beneficial overrides from 66 to 37 across 160 decisions (−43.9%) while improving mean 6-step progress on both tasks.'
  },

  // Table 5b: Cross-proposer transfer (120 paired pools per regime, identical frozen verifier & thresholds)
  proposerTable: {
    cols: ['Proposer Regime', 'Strongest Baseline', 'CoWAM (Ours)', 'Success Gain', 'False', 'Harm'],
    better: [null, null, null, null, null, null],
    rows: [
      ['X-WAM', '66/120 (55.0%)', '78/120 (65.0%)', '+10.0 pp', '5/120', '1/120', 'ours'],
      ['LeWorldModel', '60/120 (50.0%)', '75/120 (62.5%)', '+12.5 pp', '7/120', '1/120', 'ours'],
      ['Mixed pool', '70/120 (58.3%)', '85/120 (70.8%)', '+12.5 pp', '6/120', '1/120', 'ours']
    ],
    note: 'All three proposer families reuse the exact same frozen verifier ensemble and validation-selected gate thresholds without per-proposer retraining.'
  },

  // Table S12: Joint threshold sensitivity explorer
  thresholds: [
    { scale: '0.75×', tag: 'Strict', region: 'Conservative', cls: 'safe', valid: 130, falseN: 2, harmN: 0, note: 'Zero harmful interventions on matched negatives while still outperforming every deployable baseline (best baseline: 126/150).' },
    { scale: '0.90×', tag: 'Tight', region: 'Low-risk', cls: 'safe', valid: 138, falseN: 3, harmN: 1, note: 'High valid conversion (92.0%) with only 1.7% false overrides across 180 matched negatives.' },
    { scale: '1.00×', tag: 'Default', region: 'Validation-selected', cls: '', valid: 140, falseN: 5, harmN: 1, note: 'Validation-frozen operating point on the efficient frontier: 93.3% valid selection, 2.8% false, and 0.6% harmful overrides.' },
    { scale: '1.10×', tag: 'Relaxed', region: 'Permissive', cls: 'dev', valid: 142, falseN: 10, harmN: 3, note: 'Adds +2 rescues at the cost of doubling false interventions (5 → 10/180).' },
    { scale: '1.25×', tag: 'Loose', region: 'Permissive', cls: 'dev', valid: 144, falseN: 18, harmN: 5, note: 'Pushing to 144/150 rescues incurs 13 extra false overrides compared to the validation-selected 1.00× default.' }
  ],

  // Table 4a & 4b: Mechanism & learned representation ablations
  ablationGate: {
    cols: ['Variant', 'Valid ↑ (%)', 'False ↓ (%)', 'Harm ↓ (%)'],
    better: [null, 'max', 'min', 'min'],
    digits: [null, 1, 1, 1],
    rows: [
      ['Full CoWAM', 93.3, 2.8, 0.6, 'ours'],
      ['Contract-only', 76.7, 11.1, 1.7],
      ['Scalar verifier', 69.3, 17.2, 2.8],
      ['No event conditioning', 74.7, 10.0, 1.7],
      ['No depth', 85.3, 5.6, 1.1],
      ['No uncertainty bound', 94.7, 14.4, 3.3],
      ['No baseline preservation', 96.7, 28.9, 7.8]
    ],
    note: 'Removing uncertainty bounds or nominal preservation triggers sharp jumps in false overrides (26/180 and 52/180 vs. 5/180; Bonferroni-adjusted exact p ≤ 0.0035 and p ≤ 1.2×10⁻⁹).'
  },
  ablationRep: {
    cols: ['Representation', 'AUPRC ↑', 'Pair Acc. ↑', 'ECE ↓'],
    better: [null, 'max', 'max', 'min'],
    digits: [null, 2, 2, 2],
    rows: [
      ['Current only', 0.68, 0.66, 0.12],
      ['Current + action', 0.75, 0.73, 0.09],
      ['No future', 0.71, 0.69, 0.11],
      ['Future-Consensus', 0.60, 0.61, 0.15],
      ['Scalar verifier', 0.80, 0.79, 0.06],
      ['Future shuffled', 0.63, 0.62, 0.14],
      ['CoWAM (Ours)', 0.92, 0.89, 0.03, 'ours']
    ],
    note: 'Evaluated on 1,200 task-seed-disjoint groups (9,600 candidate records). Shuffling predicted futures across candidates drops AUPRC from 0.92 to 0.63, confirming reliance on candidate-specific temporal forecasts.'
  }
};
