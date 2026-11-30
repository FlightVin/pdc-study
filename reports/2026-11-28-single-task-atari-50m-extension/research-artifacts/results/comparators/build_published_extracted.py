import re,sys,json,os,statistics as st
PDF=sys.argv[1]; RAW=sys.argv[2]; OUT=sys.argv[3]
SHA='1cba1f9ada33d018e6e0b24793a2095b6da8a0f6'
NUM=re.compile(r'[-−]?\d[\d,]*\.?\d*')
def nums(s): return [float(x.replace(',','').replace('−','-')) for x in NUM.findall(s)]
GAMES={'Asterix':r'asterix','Breakout':r'breakout','Frostbite':r'frostbite','MsPacman':r'ms\.?\s?pac-?man',
 'Pong':r'pong','Qbert':r'q\*?bert','Seaquest':r'seaquest','SpaceInvaders':r'space\s?invaders'}
def rows(fn,lo,hi,ncol):
    L=open(os.path.join(PDF,fn)).read().split('\n'); out={}
    for g,p in GAMES.items():
        hits=[(i+1,L[i]) for i in range(lo-1,hi) if re.match(r'\s*'+p+r'\b',L[i],re.I)]
        if not hits: continue
        vals=[nums(re.sub(r'^\s*'+p,'',l,flags=re.I)) for _,l in hits]
        assert all(v==vals[0] for v in vals),(fn,g,vals)
        v=vals[0]; assert len(v) in (ncol if isinstance(ncol,tuple) else (ncol,)),(fn,g,v)
        out[g]=(hits[0][0],v)
    return out
recs=[]; sources={}
def add(src,method,game,score,table,url,**kw):
    r=dict(source=src,method=method,game=game,raw_score=score,value_type='reported',source_url=url,table=table); r.update(kw); recs.append(r)

# ---------- A. Dopamine ----------
import collections
base=f'https://raw.githubusercontent.com/google/dopamine/{SHA}/baselines/atari/data/'
dop_proto_common=dict(frames='200 iterations x 250,000 agent steps x 4 = 200M frames (iteration = 1M frames)',frame_skip=4,sticky_actions=0.25,
  action_set='minimal (Dopamine atari_lib default; not stated in data files)',episode_cap='27,000 agent steps = 108,000 frames (Runner.max_steps_per_episode)',
  eval_protocol='NONE: values are average undiscounted return of TRAINING episodes in the iteration (epsilon-greedy with epsilon_train=0.01 after 250K-step linear decay); no no-op starts',
  eval_epsilon='not applicable (training return); epsilon_train=0.01; configured epsilon_eval=0.001 is unused under continuous_train',
  seeds=5,policy='one policy per game (single-task)',checkpoint='final iteration of the curve',score_kind='training-episode return (mean over training episodes within the final 1M-frame iteration), mean over 5 runs')
sources['dopamine_jax_cnn']=dict(citation='Dopamine baselines, JAX agents, Nature-DQN CNN network (baselines/atari/data/<game>_CNN.json), plotted on baselines/atari/plots.html',
  pin=f'google/dopamine@{SHA} (master on 2026-11-30; data files last changed 2024-10-25)',
  protocol=dict(dop_proto_common, final_iteration_index=199, iterations_in_file='0..199 (200)', agents_in_file=['DQN','C51','Rainbow','QR-DQN','IQN']),
  evidence=[f'https://raw.githubusercontent.com/google/dopamine/{SHA}/dopamine/jax/agents/rainbow/configs/c51.gin : "create_runner.schedule = \'continuous_train\'", "sticky_actions = True", "Runner.max_steps_per_episode = 27000", "Runner.num_iterations = 200", "Runner.training_steps = 250000"',
   f'https://raw.githubusercontent.com/google/dopamine/{SHA}/dopamine/discrete_domains/run_experiment.py class TrainRunner: "The `TrainRunner` differs from the base `Runner` class in that it does not [run] the evaluation phase."',
   f'https://raw.githubusercontent.com/google/dopamine/{SHA}/baselines/atari/plots.html: "This page provides a quick visualization of the training runs for all our Jax agents and networks."',
   'Castro et al. 2018, arXiv:1812.06110v1 Sec. 4.2: "Dopamine supports two schedules for running jobs: train and train and eval. The former only measures average score during training ... Machado et al. (2018) advocate for reporting the learning curves during training, necessitating only the train schedule. ... restricting to training curves is sufficient."'],
  caveats=['Data files hold only {Iteration, Value, Agent}; no run/seed id. For _CNN/_Impala files rows are grouped by iteration (5 rows per iteration); per-run values are listed by position within the iteration, and the run identity across iterations is NOT verified.',
   'Agent hyperparameters per JAX gin configs (dqn.gin uses Adam lr 6.25e-5; c51.gin lr 2.5e-4, vmax 10, 51 atoms, n=1, uniform replay; rainbow.gin per Hessel et al. but with sticky actions).',
   'Value = mean over a 5-run curve point computed by us from the file (plots show mean with 95% CI via Vega-Lite aggregate).'])
sources['dopamine_jax_impala']=dict(sources['dopamine_jax_cnn'],citation='Dopamine baselines, JAX agents, Impala ResNet network (baselines/atari/data/<game>_Impala.json)')
sources['dopamine_jax_impala']=json.loads(json.dumps(sources['dopamine_jax_impala'])); sources['dopamine_jax_impala']['caveats']=sources['dopamine_jax_cnn']['caveats']+['Impala ResNet encoder, not the Nature CNN: not architecture-matched. Some agent/game cells have fewer than 5 rows at iteration 199 (n recorded per record).']
sources['dopamine_legacy']=dict(citation='Dopamine legacy baselines (baselines/atari/data/<game>.json), plotted on baselines/atari/legacy_plots.html ("training runs for all our legacy TensorFlow (and some Jax) agents")',
  pin=f'google/dopamine@{SHA}',
  protocol=dict(dop_proto_common, final_iteration_index=198, iterations_in_file='0..198 (199 points; iteration 199 absent)',frames='199 iterations x 1M frames = 199M frames at the last point',
    agents_in_file=['DQN','C51','Rainbow','IQN','Quantile (JAX)','DQN (Adam + MSE in JAX)'],
    eval_protocol='training-episode return per Dopamine paper Sec. 4.2 and legacy_plots.html ("training runs"); legacy TF gin files do not set create_runner.schedule (default continuous_train_and_eval), so the file itself does not prove train vs eval'),
  evidence=[f'https://raw.githubusercontent.com/google/dopamine/{SHA}/dopamine/tf/agents/rainbow/configs/c51.gin : sticky_actions = True, max_steps_per_episode = 27000, epsilon_train 0.01, epsilon_eval 0.001',
            'Castro et al. 2018, arXiv:1812.06110v1 Sec. 4.2 (quoted under dopamine_jax_cnn)'],
  caveats=['Rows are contiguous per agent: 5 blocks of iterations 0..198. Per-run values listed by block order (run identity inferred from row order).','Legacy TF agents (DQN/C51/Rainbow/IQN) used legacy hyperparameters (README table: target update 32K frames, min history 80K frames, RMSProp for DQN).'])
for key,suf in [('dopamine_jax_cnn','_CNN'),('dopamine_jax_impala','_Impala'),('dopamine_legacy','')]:
    for g,fn in [('Asterix','asterix'),('Breakout','breakout'),('Frostbite','frostbite'),('MsPacman','mspacman'),('Pong','pong'),('Qbert','qbert'),('Seaquest','seaquest'),('SpaceInvaders','spaceinvaders')]:
        d=json.load(open(os.path.join(RAW,'dopamine',fn+suf+'.json')))
        mx=max(r['Iteration'] for r in d)
        per=collections.defaultdict(list)
        for r in d:
            if r['Iteration']==mx: per[r['Agent']].append(r['Value'])
        for a,v in per.items():
            url=base+fn+suf+'.json'
            add(key,a,g,round(st.mean(v),3),f'final iteration {mx}',url,aggregate='mean over runs (computed from file)',n_runs=len(v),
                std_over_runs=round(st.stdev(v),3) if len(v)>1 else None,per_run_values=[round(x,3) for x in v],per_run_identity='inferred from row order' )
# ---------- B. Machado ----------
MU='https://arxiv.org/pdf/1709.06009v2'
sources['machado2018']=dict(citation='Machado et al. 2018, Revisiting the Arcade Learning Environment, JAIR 61; arXiv:1709.06009v2',pin='arXiv:1709.06009v2 (PDF fetched 2026-11-30)',
  protocol=dict(frames='scores at 10M/50M/100M/200M frames',frame_skip=5,sticky_actions=0.25,action_set='full (18 actions)',episode_cap='18,000 frames (5 minutes)',
   eval_protocol='no separate evaluation: per trial, average of the last 100 TRAINING episodes ending at k frames (including the episode in which k is exceeded); no no-op starts; lives signal not used',
   eval_epsilon='not applicable (training return); final exploration epsilon 0.01 (DQN Table 6; Blob-PROST Table 7)',seeds='DQN: 5 trials; Sarsa(lambda)+Blob-PROST: 24 trials',
   policy='one policy per game',checkpoint='learning-curve value at k frames',score_kind='training-episode return, mean over trials; (std over trials) reported in parentheses'),
  evidence=['Appendix B.1: "We obtained the result of each trial by averaging over the last 100 episodes that led the agent to observe a total of k frames."','Sec 6.1: "evaluating the final performance while learning, at 10, 50, 100 and 200 million frames."','Table 5: Max. episode length 18,000; Frame skip 5; Action set Full'],
  caveats=['Frame skip 5, not 4; full action set; 18K-frame cap. Not protocol-matched beyond sticky 0.25.','Table 3 (Blob-PROST) values differ slightly from Table 8 for the same games (e.g. Asterix 200M: 4,395.2 vs 4,358.0); both recorded.'])
for fn,lo,hi,tab,meth,src in [('1709.06009.txt',2209,2276,'Table 8 (Appendix C)','Sarsa(lambda)+Blob-PROST','machado2018'),('1709.06009.txt',2277,2345,'Table 9 (Appendix C)','DQN','machado2018'),
                              ('1709.06009.txt',1160,1170,'Table 3 (Sec 6)','Sarsa(lambda)+Blob-PROST','machado2018'),('1709.06009.txt',1214,1222,'Table 4 (Sec 6)','DQN','machado2018')]:
    for g,(ln,v) in rows(fn,lo,hi,8).items():
        for i,fr in enumerate(['10M','50M','100M','200M']):
            add(src,meth,g,v[2*i],tab,MU,frames=fr,std_over_trials=v[2*i+1],pdf_text_line=ln)
# ---------- C. Farebrother ----------
sources['farebrother2024']=dict(citation='Farebrother et al. 2024, Stop Regressing (arXiv:2403.03950v1)',pin='arXiv:2403.03950v1',
  protocol=dict(frames='200M',frame_skip='4 (Dopamine)',sticky_actions=0.25,episode_cap='27,000 agent steps',seeds=5,policy='one policy per game (single-task online RL, 60 games)',
    eval_protocol='not stated explicitly; built on Dopamine JAX DQN+Adam / C51 (Appendix B.1); curves plotted vs Iteration',score_kind='per-game numbers NOT published as table'),
  evidence=['Appendix B.1: "Unless otherwise stated the online RL results in the paper were ran for 200M frames on 60 Atari games with five seeds per game." Table B.1: Sticky Action Probability 0.25; Maximum Steps per Episode 27,000 agent steps; Table B.3 HL-Gauss sigma/zeta 0.75.',
            'Per-game results only as plots: Figure C.1 (training curves, 60 games: DQN(Adam), C51, Two-Hot, HL-Gauss) and Figure C.2 (HL-Gauss vs MSE relative per-game improvement). Aggregates only (IQM) in main text.'],
  caveats=['No per-game table and no released score files found (GitHub repository search for released data returned only third-party reimplementations). No numbers recorded; digitizing Figure C.1 was not done.'])
# ---------- D ----------
RB='https://arxiv.org/pdf/1710.02298v1'
sources['hessel2018_rainbow']=dict(citation='Hessel et al. 2018, Rainbow (arXiv:1710.02298v1)',pin='arXiv:1710.02298v1',
  protocol=dict(frames='200M',frame_skip=4,sticky_actions=0.0,episode_cap='108K frames',eval_protocol='Table 6: 30 no-op starts; Table 5: human starts; 200 testing episodes',eval_epsilon='not stated in tables (Rainbow uses noisy nets)',
   seeds='not stated for tables (IQN paper Table 1 lists Rainbow as 2 seeds)',policy='one policy per game',checkpoint='BEST: "from the agent snapshot that obtained the highest score during training"',score_kind='evaluation return'),
  caveats=['DQN, DDQN etc. columns are published scores from earlier papers (different protocols); Distrib. DQN (=C51) and Rainbow are Hessel et al.\'s own evaluations.'])
for lo,hi,tab,ncol,cols in [(664,720,'Table 5 (human starts)',8,{'DQN (published)':0,'Distrib. DQN (C51)':5,'Rainbow':7}),(722,779,'Table 6 (30 no-op starts)',7,{'DQN (published)':0,'Distrib. DQN (C51)':4,'Rainbow':6})]:
    for g,(ln,v) in rows('1710.02298.txt',lo,hi,ncol).items():
        for m,i in cols.items(): add('hessel2018_rainbow',m,g,v[i],tab,RB,pdf_text_line=ln)
IQ='https://arxiv.org/pdf/1806.06923v1'
sources['dabney2018_iqn']=dict(citation='Dabney et al. 2018, IQN (arXiv:1806.06923v1)',pin='arXiv:1806.06923v1',
  protocol=dict(frames='200M',frame_skip=4,sticky_actions=0.0,episode_cap='not stated in table',eval_protocol='30 no-op starts',eval_epsilon='not stated',seeds='single seed per Figure 7 caption ("Raw scores for a single seed across all games")',
    policy='one policy per game',checkpoint='best (Sec 5: "comparison ... in terms of their best, human-normalized, scores per game"); Figure 7 itself does not say',score_kind='evaluation return'),
  caveats=['Per-game table is labelled Figure 7 (a table in the appendix). DQN and Prior.Duel. columns are reference values from Wang et al. 2016.'])
for g,(ln,v) in rows('1806.06923.txt',780,830,6).items():
    for m,i in {'QR-DQN':4,'IQN':5}.items(): add('dabney2018_iqn',m,g,v[i],'Figure 7 (appendix table)',IQ,pdf_text_line=ln)
MZ='https://arxiv.org/pdf/1911.08265v2'
sources['schrittwieser2020_muzero']=dict(citation='Schrittwieser et al. 2020, MuZero (arXiv:1911.08265v2)',pin='arXiv:1911.08265v2',
  protocol=dict(frames='20.0B env frames per game (Table 1, large-data MuZero); per-game tables are for this agent, not MuZero Reanalyze 200M',frame_skip='not stated in tables',sticky_actions='not used (not mentioned)',
   episode_cap='108K frames (30 min)',eval_protocol='Table S1: 30 random no-op starts; Table S2: human starts; mean over 1000 episodes; 50 simulations per move',eval_epsilon='not applicable (MCTS)',
   seeds='not stated for Tables S1/S2',policy='one policy per game',checkpoint='not stated',score_kind='evaluation return'),caveats=['MuZero Reanalyze (200M frames) per-game scores are not tabulated.'])
for lo,hi,tab,nc in [(760,830,'Table S1 (30 no-op starts)',(6,7)),(831,900,'Table S2 (human starts)',5)]:
    for g,(ln,v) in rows('1911.08265.txt',lo,hi,nc).items(): add('schrittwieser2020_muzero','MuZero',g,v[-2],tab,MZ,pdf_text_line=ln)
A57='https://arxiv.org/pdf/2003.13350v1'
sources['badia2020_agent57']=dict(citation='Badia et al. 2020, Agent57 (arXiv:2003.13350v1)',pin='arXiv:2003.13350v1',
  protocol=dict(frames='tens of billions; not stated per game (human benchmark on Skiing passed after 78B frames)',frame_skip=4,sticky_actions=0.0,episode_cap='30 min',
   eval_protocol='separate evaluator process; 30 random no-ops (Table 2); windowed mean over 50 episodes',eval_epsilon='not stated (evaluator uses bandit-selected policy)',seeds=6,
   policy='one policy per game',checkpoint='MAX over training of the seed-averaged curve ("we report the maximum over training as their final score")',score_kind='evaluation return; ± as printed (dispersion type not stated in table)'),
  caveats=['Table is section H.4 "Atari 57 Table of Scores" (unnumbered). Full action set (Table 2).'])
for g,(ln,v) in rows('2003.13350.txt',1380,1430,7).items(): add('badia2020_agent57','Agent57',g,v[2],'Appendix H.4 Atari 57 Table of Scores',A57,plus_minus=v[3],pdf_text_line=ln)
ME='https://arxiv.org/pdf/2209.07550v1'
sources['kapturowski2023_meme']=dict(citation='Kapturowski et al. 2023, MEME "Human-level Atari 200x faster" (arXiv:2209.07550v1)',pin='arXiv:2209.07550v1',
  protocol=dict(frames='200M and 1B per game',frame_skip=4,sticky_actions='Table 5: off; Table 6: on in training and evaluation (Machado et al. 2018; probability not restated)',episode_cap='108,000 frames (Table 3)',
   eval_protocol='separate evaluator running the greedy policy with EMA eval parameters (App. D); no-op starts not stated',eval_epsilon='greedy (App. D)',seeds='Table 5: 6 seeds; Table 6: 5 seeds',
   policy='one policy per game ("the agent is separately trained on each game")',checkpoint='score at the frame budget from the evaluator curve (final vs max not stated for tables)',score_kind='evaluation return, ± as printed'),
  caveats=['Table 5 also lists Agent57 @1B and @90B (MEME authors\' runs); recorded.'])
for g,(ln,v) in rows('2209.07550.txt',2150,2200,8).items():
    for m,i in {'Agent57 @1B (MEME Table 5)':0,'Agent57 @90B (MEME Table 5)':2,'MEME @200M':4,'MEME @1B':6}.items():
        add('kapturowski2023_meme',m,g,v[i],'Table 5 (no sticky)',ME,plus_minus=v[i+1],sticky=0.0,pdf_text_line=ln)
for g,(ln,v) in rows('2209.07550.txt',2220,2280,4).items():
    for m,i in {'MEME @200M':0,'MEME @1B':2}.items():
        add('kapturowski2023_meme',m,g,v[i],'Table 6 (sticky actions, train+eval)',ME,plus_minus=v[i+1],sticky='on',pdf_text_line=ln)
BB='https://arxiv.org/pdf/2305.19452v3'
sources['schwarzer2023_bbf']=dict(citation='Schwarzer et al. 2023, BBF (arXiv:2305.19452v3)',pin='arXiv:2305.19452v3',
  protocol=dict(frames='Atari 100k: 100K agent steps = 400K frames',frame_skip=4,sticky_actions=0.0,episode_cap='not stated',eval_protocol='not stated in paper (standard Atari 100k)',eval_epsilon='not stated',
   seeds='50 per game for BBF (Table A.1 caption)',policy='one policy per game',checkpoint='end of 100K steps',score_kind='evaluation return'),
  caveats=['SpaceInvaders is not in the Atari 100k game set: no value.','Sticky-action BBF results are plotted only (Figure 9 etc.), no per-game table.'])
for g,(ln,v) in rows('2305.19452.txt',930,960,9).items(): add('schwarzer2023_bbf','BBF',g,v[8],'Table A.1',BB,pdf_text_line=ln)
out=dict(generated='2026-11-30',note='Raw per-game scores only; value_type "reported" = copied from a table or released data file. No values digitized from plots. HNS to be recomputed with DQN Zoo table.',
  our_protocol='single-task C51/HL-Gauss/distributional variant, Dopamine-style JAX, 50M agent steps = 200M frames, sticky 0.25 train+eval (also sticky 0.0 eval), no no-op starts, epsilon_eval 0.001, minimal action set, 108K-frame cap, final checkpoint, 100 eval episodes, 2 seeds',
  sources=sources,not_obtained={'farebrother2024':'no per-game numbers published (plots only)'},records=recs)
json.dump(out,open(OUT,'w'),indent=1,ensure_ascii=False)
c=collections.Counter((r['source'],r['table']) for r in recs)
for k,n in sorted(c.items()): print(n,k)
print(len(recs))
