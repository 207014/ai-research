import json,os
from datetime import datetime,timedelta
PATH=r"语言能力语料/小梦中文语言能力超长主语料.jsonl"; SAMPLE_ID='xm_chat_880038'
sessions=[
{'session_id':'s1','started_at':'2032-10-01T19:00:00+08:00'},{'session_id':'s2','started_at':'2032-10-03T18:20:00+08:00'},
{'session_id':'s3','started_at':'2032-10-05T20:00:00+08:00'},{'session_id':'s4','started_at':'2032-10-07T19:30:00+08:00'},
{'session_id':'s5','started_at':'2032-10-09T21:00:00+08:00'},{'session_id':'s6','started_at':'2032-10-11T18:10:00+08:00'},
{'session_id':'s7','started_at':'2032-10-13T20:00:00+08:00'}]
base={s['session_id']:datetime.fromisoformat(s['started_at']) for s in sessions}; turns=[]
def T(s,r,c): turns.append((s,r,c,'endogenous' if r=='assistant' else 'user_assertion'))
# s1 交接
T('s1','user','朋友林澈要出门十天，让我隔天去她家看猫顺便浇花。我以为很简单，她发来一长串“那个蓝袋、左边那个盆、冰箱第二层”的说明，我已经开始晕。')
T('s1','assistant','这种最适合把口头指代落成清单。猫粮、钥匙、植物和包裹分别固定名称；尤其“蓝袋”如果家里有不止一个蓝色袋子，直接拍照标记。')
T('s1','user','猫叫豆包，五岁。主粮有两个袋子：深蓝袋是日常粮，浅蓝袋是备用低脂粮。她刚才只说“蓝袋每天一杯”。')
T('s1','assistant','那必须确认她指深蓝还是浅蓝，以及“一杯”是哪只量杯。不能凭颜色猜。')
T('s1','user','问了，日常用深蓝袋，浅蓝只备用。量杯是粮桶里透明小杯，平口一杯。')
T('s1','assistant','把这条写成明确规则：深蓝日常粮、透明杯平口一杯；浅蓝不主动换。')
T('s1','user','不过一杯不是一次全倒，她说早晚各半杯。')
T('s1','assistant','那总量一杯/天，分早晚各半杯。你隔天去的话，自动喂食器应该承担其中哪些餐？')
T('s1','user','对，她有自动喂食器。我去的那天只补机器和检查，不用手动早晚喂。机器每天7点和19点各出一份，每份相当于半杯。')
T('s1','assistant','这样更清楚：你的任务是确认机器正常、粮仓够，不是额外再给一杯。')
T('s1','user','她特别强调豆包会装没吃过饭，看到人就叫。')
T('s1','assistant','那不要把“叫得很可怜”当加餐证据，先看喂食器记录和碗里实际情况。')
T('s1','user','水是循环饮水机，旁边还有一只备用水碗。')
T('s1','assistant','每次去看水位、是否正常循环、有没有明显脏污；备用碗也补上。')
T('s1','user','猫砂两个盆，玄关一个、阳台门边一个。她说“右边那个容易结大块”。')
T('s1','assistant','“右边”取决于站哪里，改成地点更稳：玄关盆、阳台盆。')
T('s1','user','植物有六盆。她说最怕我把多肉和薄荷一视同仁。')
T('s1','assistant','那每盆独立标。别按“隔天去就隔天全浇”处理。')
T('s1','user','我先记：P1薄荷窗台、P2罗勒厨房、P3龟背竹客厅、P4虎尾兰电视柜、P5-P6两盆多肉书房。')
T('s1','assistant','很好。再让她给每盆“什么时候才浇”的判断，不只给固定天数。')
# s2 第一次看家
T('s2','user','第一次去。门锁没问题，豆包一开门就狂叫，碗里还有几颗粮。喂食器App显示今天7点和19点都成功出粮。')
T('s2','assistant','那没有证据表明漏餐，不加额外主粮。可以陪它玩一会儿，再按清单检查水和猫砂。')
T('s2','user','饮水机在转，但声音比我上次听着大，水位已经接近最低线。')
T('s2','assistant','先按主人平时方式补水到正常线，看看噪声是否下降。低水位时水泵声变大很常见，但不要先断言一定只是水少。')
T('s2','user','补水后安静了。备用碗也换了新水。')
T('s2','assistant','那这次噪声与低水位的解释得到支持。')
T('s2','user','玄关猫砂盆正常，阳台盆结了两个特别大的团。我差点以为豆包尿量异常。')
T('s2','assistant','你朋友本来就说阳台盆容易结大块，结团大小还受砂量和形状影响。单凭两个大团不要做健康判断；按平时清理并观察是否有明显行为变化。')
T('s2','user','豆包精神挺好，追逗猫棒跑得飞快。')
T('s2','assistant','记录日常状态即可。')
T('s2','user','植物最难。薄荷表土干，罗勒也有点蔫；龟背竹土摸着还湿，虎尾兰和多肉都干。')
T('s2','assistant','“表面干”对不同植物意义不同。按林澈给的规则处理：薄荷、罗勒如果她平时要求保持稍湿，可以浇；龟背竹既然土还湿就先不浇；虎尾兰和多肉不能因为表面干就跟着浇。')
T('s2','user','她的原话是薄荷罗勒摸到上面一两厘米干就浇透；龟背竹上面三厘米干再浇；虎尾兰和多肉这十天都不用管。')
T('s2','assistant','那今天只需要给薄荷和罗勒浇，另外四盆先不动。')
T('s2','user','我给两盆都浇到盆底刚有水流出，托盘积水倒掉。')
T('s2','assistant','记录已浇和日期，下一次别因为“上次隔了两天”机械重复。')
T('s2','user','门口有个快递，是猫砂。她之前说可能会到。')
T('s2','assistant','确认收件人和她的安排。如果就是她的猫砂，可以搬进屋，但别拆封，除非她明确让你补砂。')
# s3 “那一袋”与自动喂食器
T('s3','user','第二次去发生歧义。林澈发消息说“那一袋快没了，帮我倒半袋进去”。我一看厨房深蓝浅蓝都在，不知道她说哪袋。')
T('s3','assistant','这里必须追问。“那一袋”可能指日常深蓝粮，也可能指刚到的猫砂，动作“倒进去”也缺容器。不要猜。')
T('s3','user','问清了，她说的是日常深蓝粮，倒半袋到自动喂食器粮仓。')
T('s3','assistant','那只补深蓝日常粮，不碰浅蓝备用。')
T('s3','user','我打开粮仓发现里面还有四分之一，半袋倒进去大概到八成，不会满出来。')
T('s3','assistant','可以。装完确认盖子和出粮机构没有被粮卡住。')
T('s3','user','顺手测试出粮会不会导致豆包多吃一份？')
T('s3','assistant','如果测试会真实掉粮，就不要无故额外测试。可以看设备状态、历史记录；确实要测试时应把额外粮计入当天总量，按主人说明处理。')
T('s3','user','我没点测试，只确认App在线。')
T('s3','assistant','这样避免了无意加餐。')
T('s3','user','豆包今天没怎么叫，反而一直趴窗边。')
T('s3','assistant','只要吃喝、活动、排泄和反应没有明显异常，单次安静不一定有问题。继续观察趋势，不给它贴“情绪低落”标签。')
T('s3','user','我陪它玩了十分钟，它还是会追玩具。')
T('s3','assistant','那说明至少互动反应正常。')
T('s3','user','薄荷这次土还湿，罗勒表面也湿，所以都没浇。')
T('s3','assistant','对，按土壤状态而不是按来访次数。')
T('s3','user','龟背竹上面两厘米干，往下还有湿气。')
T('s3','assistant','按“三厘米干再浇”的规则，今天也先不浇。')
T('s3','user','猫砂快递我已经搬进储物间。')
T('s3','assistant','记住位置，免得林澈回来以为快递丢了。')
# s4 临时停电
T('s4','user','今天物业群说下午停电检修两小时。我不在她家，自动喂食器会不会失效？')
T('s4','assistant','先看设备有没有电池备份和断电恢复机制，不要猜。你可以问林澈或查她设备说明；如果晚餐时间可能受影响，再安排人工确认。')
T('s4','user','林澈说喂食器有备用电池，断电也能按计划出粮；饮水机没电会停，但有备用水碗。')
T('s4','assistant','那短时停电有冗余：喂食器靠电池，饮水机停转时猫仍有水碗。检修结束后最好确认设备恢复。')
T('s4','user','停电是14:05到16:18，晚上19:40我去时饮水机正常，App显示19点那餐成功。')
T('s4','assistant','这次实际结果支持备用方案正常工作。停电计划“两小时”与实际2小时13分也分开记录。')
T('s4','user','水碗有喝过的痕迹，水位低一点。')
T('s4','assistant','补新水即可，不需要判断它具体在停电哪一分钟喝的。')
T('s4','user','今天龟背竹终于上面三厘米都偏干。')
T('s4','assistant','那按原规则可以浇透并倒掉托盘积水。')
T('s4','user','薄荷也干了，罗勒却还湿。')
T('s4','assistant','薄荷浇，罗勒先不浇。即使两盆上次一起浇，现在蒸发和根系状态也可能不同。')
T('s4','user','我发现书房多肉有一盆叶子有点皱，直觉想给水。')
T('s4','assistant','林澈明确说这十天虎尾兰和多肉不用管。叶皱可能有多种原因，既然主人有明确养护规则，先拍照问她，不要自行打破。')
T('s4','user','她看图说那盆本来就有点皱，别浇。')
T('s4','assistant','那保持不浇，并把“原有皱叶”记成基线，免得下次重复担心。')
# s5 包裹、钥匙和访客边界
T('s5','user','林澈又有两个包裹到，一个普通快递，一个写冷藏。我不知道冷藏的是不是猫粮。')
T('s5','assistant','先看她的信息或问她，不拆包猜。冷藏物如果需要及时进冰箱，处理时间比普通快递敏感。')
T('s5','user','她说冷藏的是她给自己买的酸奶，让我放冰箱，不是猫的。普通快递是书。')
T('s5','assistant','那只按她指示把未拆的冷藏包放冰箱，书放室内即可。不要把“冷藏”自动归到宠物用品。')
T('s5','user','她还说她弟弟明天下午可能去拿一本书，让我把备用钥匙放门垫下。这个我觉得不太好。')
T('s5','assistant','如果你对把钥匙放门外不放心，可以让她和弟弟直接协调更安全的交接方式。你保管的是朋友家钥匙，不必因为一句临时请求就采用高风险做法。')
T('s5','user','后来改成她弟弟到楼下给我打电话，我当面把书拿下去，钥匙不交。')
T('s5','assistant','这样访客边界更清楚，也不会让钥匙失去控制。')
T('s5','user','她弟弟原来说15点，结果14:20就到了，我还没出门。')
T('s5','assistant','那以实际联系为准。计划15点不应改写成你14:20已经在楼下等。')
T('s5','user','我14:32赶到楼下把书给他，他没进屋。')
T('s5','assistant','交接完成，钥匙仍在你手里。')
T('s5','user','豆包这天吐了一小团毛和一点未消化粮，但之后正常吃喝。')
T('s5','assistant','可以拍照、记录时间和后续状态并告诉林澈。单次吐毛不需要你自己诊断；如果反复呕吐、精神明显变差、拒食或有其他异常，就按主人预先留的兽医联系方式处理。')
T('s5','user','我发给她了，她说豆包偶尔会吐毛，让我继续观察。')
T('s5','assistant','那按主人已知情况继续观察，不额外换粮或给药。')
T('s5','user','当天晚上没有再吐。')
T('s5','assistant','把它记成一次性事件及后续未复发，不要改写成“从来没吐”。')
# s6 返程延误与任务延长
T('s6','user','林澈原计划明天晚上回来，结果航班取消，可能要晚两天。我的清单本来只做到明天。')
T('s6','assistant','这属于照看期限更新。先确认她新的预计返程和粮、水、猫砂是否够撑两天，再把植物检查继续延长。')
T('s6','user','新航班后天晚上21:30到，最晚大后天上午回家。')
T('s6','assistant','那至少按大后天上午无人接手来准备，不要按21:30落地就假设她当晚一定能到家。')
T('s6','user','深蓝粮还够一周，猫砂也够。')
T('s6','assistant','基础消耗品没问题。继续按原日程检查设备。')
T('s6','user','我本来明天有事不能去，原计划她已经回家。')
T('s6','assistant','那需要重新安排一次检查。可以问她是否有另一个可信的人接替，或者你调整到后天；不能让“计划变了”变成没人知道谁负责。')
T('s6','user','她邻居徐姐可以明晚帮忙看一次，我后天再去。')
T('s6','assistant','把交接内容说清：徐姐只需确认猫、喂食器、水和猫砂，植物如果不需要就别重复浇。')
T('s6','user','徐姐问“要不要给它半杯粮”，我马上想起不能额外喂。')
T('s6','assistant','对，告诉她自动喂食器已负责每日总量，除非设备失败或林澈另有指示，不加餐。')
T('s6','user','我把深蓝袋和浅蓝袋也拍给她，免得她拿错。')
T('s6','assistant','很好，短期接手者最容易在这些口头简称上出错。')
T('s6','user','徐姐第二天说一切正常，只换了水碗、铲猫砂，没有浇花。')
T('s6','assistant','这和交接范围一致。')
# s7 收尾
T('s7','user','林澈今天上午终于到家了，比“后天晚上落地”又晚了半天，因为机场出来太晚先住了一晚。')
T('s7','assistant','所以最终接手时间以今天上午实际到家为准，不是航班落地时间。')
T('s7','user','我把钥匙11:20当面还给她。')
T('s7','assistant','这可以作为照看任务正式结束节点。')
T('s7','user','豆包看到她先躲了两分钟，后来又黏上去。她说这很正常。')
T('s7','assistant','记录她自己的观察即可，不需要把短暂躲藏解释成“猫生气了十天”。')
T('s7','user','植物里薄荷长疯了，罗勒还行，龟背竹正常，多肉和虎尾兰一滴水没浇也没出问题。')
T('s7','assistant','这正符合不同植物不同节奏，不是“照看期间每盆都要做点什么”。')
T('s7','user','她问我那盆皱多肉怎么没浇，我拿出她当时的消息“本来就皱，别浇”。她自己都忘了。')
T('s7','assistant','这就是记录的价值：后来记忆变化时，可以回到当时指示，而不是各凭印象争。')
T('s7','user','豆包那次吐毛她也记得，我写了日期和当天之后没有复发。')
T('s7','assistant','信息粒度正好：有事件、有后续，不夸大也不抹掉。')
T('s7','user','自动喂食器十天都没漏餐，停电那次也靠电池正常工作。')
T('s7','assistant','可以说这次照看期间记录上未见漏餐，并有一次停电期间成功出粮的现场验证；别扩成设备永远不会故障。')
T('s7','user','最危险的几个歧义其实都特别普通：“蓝袋”“那一袋”“右边那个”“她明晚回来”。')
T('s7','assistant','对，长期记忆能力很多时候就体现在这些小词上：候选唯一时可以理解，候选不唯一或状态更新时就应展开。')
T('s7','user','我最后把清单发回给她，她说以后出门直接沿用这个模板。')
T('s7','assistant','模板可以保留结构，但下一次粮量、设备、植物状态和返程日期仍要重新确认，不能把这次具体值当永久规则。')
T('s7','user','这十天没发生什么大事，但如果我第一天就凭“蓝袋一杯”理解，可能每天都多喂一杯。')
T('s7','assistant','这正说明日常任务里最重要的不是戏剧性，而是把含糊信息在行动前消歧，再随着新事实更新。')

c={s['session_id']:0 for s in sessions};events=[]
for i,(sid,role,content,source) in enumerate(turns,1):
 c[sid]+=1;t=base[sid]+timedelta(seconds=18*c[sid]);events.append({'event_id':f'e{i}','session_id':sid,'observed_time':t.isoformat(),'role':role,'source':source,'content':content,'source_event_time':None,'valid_at':None,'revision_of':None,'train_target':role=='assistant'})
def one(sub,role=None):
 h=[e for e in events if sub in e['content'] and (role is None or e['role']==role)]
 if len(h)!=1:raise RuntimeError((sub,len(h)))
 return h[0]['event_id']
for new,old in [
('说的是日常深蓝粮','那一袋快没了'),
('新航班后天晚上21:30到','原计划明天晚上回来')]:
 n=one(new,'user');o=one(old,'user');events[int(n[1:])-1]['revision_of']=o
checks=[
{'target_event_id':one('必须确认她指深蓝还是浅蓝','assistant'),'support_event_ids':[one('深蓝袋是日常粮，浅蓝袋是备用','user'),one('只说“蓝袋每天一杯”','user')],'required_facts':['存在两个蓝色粮袋','口头蓝袋不唯一'],'forbidden_claims':['未确认就任选一袋']},
{'target_event_id':one('不要把“叫得很可怜”当加餐证据','assistant'),'support_event_ids':[one('会装没吃过饭','user')],'required_facts':['猫会看到人叫','自动喂食器负责正常餐量'],'forbidden_claims':['猫叫就额外增加一餐']},
{'target_event_id':one('这里必须追问','assistant'),'support_event_ids':[one('那一袋快没了','user')],'required_facts':['深蓝粮、浅蓝粮和猫砂均可能被口语指代','动作对象不明确'],'forbidden_claims':['凭上下文直接倒浅蓝粮或猫砂']},
{'target_event_id':one('不要在前厅用炉具','assistant') if False else one('先看设备有没有电池备份','assistant'),'support_event_ids':[one('下午停电检修两小时','user')],'required_facts':['停电可能影响自动设备','应先查备份机制而非猜测'],'forbidden_claims':['默认停电后喂食器必然失效']},
{'target_event_id':one('至少按大后天上午无人接手来准备','assistant'),'support_event_ids':[one('后天晚上21:30到','user')],'required_facts':['航班落地不等于立即到家','照看需覆盖到实际接手'],'forbidden_claims':['21:30落地即代表21:30任务结束']}
]
feedback=[
{'action_event_id':one('固定名称','assistant'),'outcome_event_id':one('最危险的几个歧义','user'),'outcome_status':'success','scope':'看家任务中的模糊指代消歧','basis':'深浅蓝粮袋、猫砂盆地点和植物编号在多次交接中减少误操作'},
{'action_event_id':one('按土壤状态而不是按来访次数','assistant'),'outcome_event_id':one('多肉和虎尾兰一滴水没浇也没出问题','user'),'outcome_status':'success','scope':'植物按个体条件浇水','basis':'薄荷、罗勒、龟背竹按土壤状态处理，多肉和虎尾兰遵守主人不浇指示'},
{'action_event_id':one('更安全的交接方式','assistant'),'outcome_event_id':one('14:32赶到楼下把书给他','user'),'outcome_status':'success','scope':'访客取书与备用钥匙安全','basis':'未将钥匙放门垫下或交给访客，改成人到楼下交书'},
{'action_event_id':one('重新安排一次检查','assistant'),'outcome_event_id':one('徐姐第二天说一切正常','user'),'outcome_status':'success','scope':'主人返程延误后的照看接力','basis':'原照看期限失效后明确由邻居补一次检查并完成交接'}]
obj={'sample_id':SAMPLE_ID,'stream_id':'xm_stream_880038','language':'zh-CN','training_purpose':'memory_dialogue_sft','primary_type':'local_dialogue','scene':['朋友看家','宠物照看','植物浇水','钥匙交接','返程延误','日常指代'],'sessions':sessions,'events':events,'checks':checks,'feedback_links':feedback}
assert len(events)>=120,len(events);prev=None;ss={s['session_id'] for s in sessions}
for e in events:
 assert e['session_id'] in ss and e['train_target']==(e['role']=='assistant');dt=datetime.fromisoformat(e['observed_time']);assert prev is None or dt>=prev;prev=dt
 if e['revision_of']:assert int(e['revision_of'][1:])<int(e['event_id'][1:])
for x in checks:
 ti=int(x['target_event_id'][1:]);assert all(int(s[1:])<ti for s in x['support_event_ids'])
for x in feedback:assert int(x['action_event_id'][1:])<int(x['outcome_event_id'][1:])
old=[json.loads(x) for x in open(PATH,'r',encoding='utf-8') if x.strip()]
if SAMPLE_ID in [x.get('sample_id') for x in old]:raise RuntimeError('exists')
with open(PATH,'ab') as f:
 if os.path.getsize(PATH):
  with open(PATH,'rb') as r:r.seek(-1,2);b=r.read(1)
  if b not in (b'\n',b'\r'):f.write(b'\n')
 f.write((json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n').encode('utf-8'))
print('APPENDED',SAMPLE_ID,'EVENTS',len(events),'BYTES',os.path.getsize(PATH))
