import json,os
from datetime import datetime,timedelta
PATH=r"语言能力语料/小梦中文语言能力超长主语料.jsonl"; SAMPLE_ID='xm_chat_880034'
sessions=[
{'session_id':'s1','started_at':'2032-03-04T17:00:00+08:00'},{'session_id':'s2','started_at':'2032-03-08T16:20:00+08:00'},
{'session_id':'s3','started_at':'2032-03-15T17:30:00+08:00'},{'session_id':'s4','started_at':'2032-03-22T18:00:00+08:00'},
{'session_id':'s5','started_at':'2032-04-02T16:40:00+08:00'},{'session_id':'s6','started_at':'2032-04-12T18:10:00+08:00'},
{'session_id':'s7','started_at':'2032-04-20T20:00:00+08:00'}]
base={s['session_id']:datetime.fromisoformat(s['started_at']) for s in sessions};turns=[]
def T(s,r,c):turns.append((s,r,c,'endogenous' if r=='assistant' else 'user_assertion'))
# s1 研究问题与设计
T('s1','user','生物社想研究校园两个小池塘为什么看起来差很多。东池水比较清，西池春天常发绿。大家第一反应是“西池富营养化更严重”。')
T('s1','assistant','可以把它当假设，不要当结论。先问你们能实际测什么：水温、pH、溶解氧、浊度、透明度、营养盐试剂盒、岸边植被和底栖小动物等。')
T('s1','user','我们只有学校的便携式温度/溶氧仪、pH计、浊度计，还有低量程硝酸盐和磷酸盐试剂盒。')
T('s1','assistant','这些足够做一个探索性比较。关键是采样位置、时间和重复方式一致，别用一次读数给整个池塘下永久结论。')
T('s1','user','东池大概25×12米，西池20×15米，都不深，最深可能不到2米。')
T('s1','assistant','可以每个池塘固定3个岸边点，避开只挑“看起来最绿”的地方。若安全和学校规定允许，再设一个可达的中部点；不要为了数据下水。')
T('s1','user','学校不允许学生下水，我们只能从岸边和小栈桥采。')
T('s1','assistant','那就按可安全到达的位置设计，不要假装样点代表整池所有深度。')
T('s1','user','我们每个点读三次，这样每池就是9个样本？')
T('s1','assistant','如果三次只是同一杯水连续读三遍，那是技术重复，不是9个独立样本。独立性来自不同位置或独立取水，而不是仪器重复读数。')
T('s1','user','那每池3个位置，各自独立取一瓶；每瓶仪器读三次。')
T('s1','assistant','这样可以同时估计位置差异和测量重复性。分析时不要把9个读数当n=9的独立空间样本。')
T('s1','user','时间想每周一次，连续六周。')
T('s1','assistant','尽量在相近时段采样，因为水温和溶解氧一天内会变。若你们专门想看昼夜变化，再另外设计日变化实验。')
T('s1','user','固定周日下午4点到5点左右。')
T('s1','assistant','很好，记录实际采样时间和天气情况。')
T('s1','user','底栖小动物怎么取？不能破坏太多。')
T('s1','assistant','可以在允许的岸边浅水区用小型网具做标准化短时扫网，观察分类后尽量原处放回；具体按老师和学校生物调查规范执行。重点是每个点用相同时间或相同扫网次数。')
T('s1','user','老师会全程在场。')
T('s1','assistant','那就让老师确认物种处理和安全边界。')
# s2 第一周测量与校准
T('s2','user','第一次正式采样前，pH计放缓冲液里读7.18，明显不对。')
T('s2','assistant','先校准再采样。若标准液本身有效且温度正常，7.18说明仪器当前需要校准或电极状态要检查。不要拿未校准读数直接比较两个池。')
T('s2','user','按老师指导做了两点校准后，pH7标准液读7.01。')
T('s2','assistant','这个状态合理得多。把校准时间和标准液批次记进当天记录。')
T('s2','user','第一周东池三个点pH大约7.4、7.5、7.4，西池8.1、8.3、8.2。')
T('s2','assistant','西池这天下午pH确实更高，但先描述差异，不直接说是藻类导致。光合作用可能影响pH，但还需结合其他证据。')
T('s2','user','溶解氧东池7.2、7.5、7.3 mg/L，西池9.8、10.1、9.6。大家很意外，以为“水绿就缺氧”。')
T('s2','assistant','下午有大量光合作用时，表层水溶解氧可能很高；夜间又可能下降。所以一次下午高氧不能排除夜间低氧，也不能简单把“绿水=低氧”固定化。')
T('s2','user','水温东池18.3℃左右，西池19.6℃左右。')
T('s2','assistant','温度也会影响氧的溶解度和生物过程，后续比较要一起看。')
T('s2','user','浊度东池4到6 NTU，西池22到28 NTU，肉眼差别和数据一致。')
T('s2','assistant','这支持西池当天下午更浑浊，但浊度可能来自藻类、悬浮泥沙或其他颗粒，不能仅靠NTU区分来源。')
T('s2','user','硝酸盐试剂盒东池大约1到2 mg/L，西池2到3；磷酸盐两个池都很低，接近试剂颜色下限。')
T('s2','assistant','低到接近检出下限时，不要过度比较小差异。尤其“0”与“低于方法能可靠分辨的范围”不是一回事。')
T('s2','user','西池表面确实有很多绿色悬浮物，我们用显微镜看见不少藻样细胞，但没能力鉴到种。')
T('s2','assistant','那记录到你们能支持的层级：显微镜下见大量藻样细胞，不虚构具体藻种。')
T('s2','user','扫网东池有蜻蜓若虫、摇蚊幼虫和小螺；西池主要是摇蚊幼虫和小螺，数量还不算少。')
T('s2','assistant','第一周只能说你们在标准化扫网中观察到这些类群。物种丰富度和水质关系复杂，别用“看到蜻蜓若虫所以一定水质好”这种单指标结论。')
# s3 加入清晨采样
T('s3','user','第二周下午结果差不多。我们想验证你说的昼夜氧变化，于是第三周加一次清晨6:30。')
T('s3','assistant','可以，但把它当独立的日变化补充，不要和原固定下午系列混成同一时间点。最好同一天清晨和下午都测。')
T('s3','user','清晨东池溶解氧6.4、6.6、6.5，西池只有4.1、3.8、4.0。')
T('s3','assistant','这与第一周下午西池接近10 mg/L形成明显昼夜差。可以讨论夜间呼吸和清晨低氧的可能机制，但仍别只凭一次日变化就断言整个季节每天都这样。')
T('s3','user','同日下午4:30再测，东池7.6左右，西池10.5左右。')
T('s3','assistant','同日清晨到下午的变化更有说服力：西池从约4升到约10.5，东池变化较小。')
T('s3','user','pH也跟着变，西池清晨7.7，下午8.5；东池变化只有0.2左右。')
T('s3','assistant','这与强光合作用消耗二氧化碳、抬高pH的机制相符，但表述可以是“与该机制一致”，而不是“已经单独证明”。')
T('s3','user','有人说这就说明西池藻类肯定更多。')
T('s3','assistant','它增加了这个假设的可信度，但pH和氧的日变化仍可能受植物、混合、温度等影响。你们还有显微镜和浊度证据，可以联合描述。')
T('s3','user','我们想算“西池氧每天波动6.5 mg/L”。')
T('s3','assistant','这次观测的清晨与下午差约6.5 mg/L，但只有两个时点，不知道真正日最低和最高，也不能写成精确“每天波动幅度”。')
T('s3','user','明白，叫“本次清晨—下午差值”。')
T('s3','assistant','更准确。')
T('s3','user','清晨采样时温度西池16.9℃，下午20.4℃。')
T('s3','assistant','把温度同时画出来，能提醒读者氧变化不只受一个过程控制。')
T('s3','user','这次我们没有做扫网，怕时间太多。')
T('s3','assistant','那不要在第三周表里复制第二周生物数据。缺测就空着。')
# s4 暴雨后变化
T('s4','user','第四周前一天晚上下了很大一场雨。下午去看，两个池都变浑，尤其东池以前很清，这次浊度到了31、34、29 NTU。')
T('s4','assistant','这是一个明显的事件条件变化。可以单列“暴雨后采样”，不要把它当普通周平均的一部分而不注明。')
T('s4','user','西池反而是35到40 NTU，只比平时高一些。')
T('s4','assistant','说明东池相对变化更大，但西池绝对浊度仍略高。相对变化和绝对水平都可以报告。')
T('s4','user','东池有一条雨水沟流入，西池没有明显地表沟。是不是东池浊度暴涨就是那条沟造成的？')
T('s4','assistant','它是很合理的候选来源，但你们没有直接测沟内悬浮物通量。可以说“暴雨后、存在雨水沟入流，与浊度升高时间一致”，不要直接证明因果。')
T('s4','user','我们在沟口附近那个点测到46 NTU，另外两个点是31和29。')
T('s4','assistant','空间梯度进一步支持沟口输入的解释，但仍可以用“支持”而不是“证明”。')
T('s4','user','硝酸盐这次东池沟口也从平时1到2升到4左右。')
T('s4','assistant','这说明暴雨入流可能同时带来溶解物或颗粒相关物质，但试剂盒精度有限，也要看其它点和后续恢复。')
T('s4','user','一周后东池浊度又降回7到9，硝酸盐约2。')
T('s4','assistant','短期回落与一次脉冲式输入的解释一致。')
T('s4','user','有人提议把暴雨这周删掉，说是异常值，会把平均数搞坏。')
T('s4','assistant','如果研究真实池塘变化，暴雨不是测量错误，而是生态系统经历的事件。可以单独分析事件周，不应为了均值好看删除。')
T('s4','user','但如果我们想比较“平常状态”的平均浊度呢？')
T('s4','assistant','可以预先定义“非暴雨后基线周”再算基线平均，同时把暴雨周独立展示。关键是规则有生态意义，不是看到数字大才临时删。')
T('s4','user','这和仪器读错一个小数点不是一类异常。')
T('s4','assistant','对，一个是真实极端事件，一个是数据错误；处理方式不应相同。')
# s5 生物采样与分类边界
T('s5','user','第五周我们重点做岸边小动物。每个点固定扫网30秒，尽量同样范围。')
T('s5','assistant','这能提升可比性，但不同水草密度仍会影响捕获，所以记录栖息地类型。')
T('s5','user','东池A点水草密，扫到蜻蜓若虫7只；B点碎石岸只2只。')
T('s5','assistant','这正说明“同一个池塘”内部栖息地也能造成差异，不要把每个点直接当池塘整体。')
T('s5','user','我们还见到一种扁扁的幼虫，不会认。有人说是蜉蝣。')
T('s5','assistant','不确定就先拍照并标“未鉴定水生昆虫幼体”。如果没有可靠检索依据，不要为了表格完整硬填蜉蝣。')
T('s5','user','后来请生物老师看，确认是蜉蝣若虫。')
T('s5','assistant','那现在可以更新分类，并保留此前未鉴定状态和确认来源。')
T('s5','user','西池也扫到两只蜉蝣若虫，和我们原来“西池肯定没有敏感生物”的想象冲突。')
T('s5','assistant','这很好地提醒你们不要把生态指标二元化。出现某类群不等于整体水质达到某个单一等级，数量、物种、季节和栖息地都重要。')
T('s5','user','摇蚊幼虫西池明显更多，三点合计41，东池16。能说西池污染更重吗？')
T('s5','assistant','摇蚊幼虫中不同类群耐受性差异也很大，且数量受底质和有机物影响。你们可以报告“本次标准化扫网中西池摇蚊幼虫更多”，不要直接等同“污染指数”。')
T('s5','user','我们没有做到种级鉴定。')
T('s5','assistant','那结论就停在你们能鉴定的分类层级。')
T('s5','user','小螺两个池都很多，根本数不完。')
T('s5','assistant','如果超过可可靠计数范围，可以改用标准面积或分级丰度，但方法一旦改了要注明，别把“很多”伪装成精确数量。')
T('s5','user','我们决定不把螺纳入数量比较，只记录出现。')
T('s5','assistant','只要这个决定和原因写清楚就可以。')
# s6 总结统计与因果争论
T('s6','user','六周数据齐了。我算非暴雨周下午平均：东池浊度大约6.5 NTU，西池25.4；西池下午pH和DO也一直更高。')
T('s6','assistant','可以作为固定下午条件下的描述性差异。记得空间独立样点只有每池3个位置、周次也重复测同一位置，不要把所有技术读数当大量独立样本。')
T('s6','user','组员想做t检验，把每周每点三次技术读数全塞进去，n一下很大。')
T('s6','assistant','那会伪造独立性。技术重复应先汇总到样点层级，重复周次又是同一固定位置的时间重复。若统计方法超出课程范围，宁可做透明的描述和图，也别用一个不合适的p值装严谨。')
T('s6','user','我们决定主要画每周三个点的散点和中位数，不做显著性星号。')
T('s6','assistant','这很适合探索性项目，读者还能看见池内差异和暴雨事件。')
T('s6','user','标题原来想叫《富营养化对校园池塘生态的影响》。')
T('s6','assistant','这个标题已经预设了“富营养化”和“影响”两个因果结论。你们没直接测完整营养状态，也没实验操纵。可以改成《校园两池塘春季水质与岸边生物的探索性比较》。')
T('s6','user','确实更老实。')
T('s6','assistant','而且不削弱项目价值，反而和证据匹配。')
T('s6','user','我们能说西池“藻类更多”吗？')
T('s6','assistant','你们有肉眼绿水、显微镜藻样细胞和更强的昼夜氧/pH变化，但没有定量叶绿素或细胞计数。可以说“多项观察与较高藻类丰度一致”，别写成精确倍数。')
T('s6','user','营养盐反而没有特别高，这会不会推翻富营养化猜想？')
T('s6','assistant','不一定。水体中无机营养盐浓度会受生物吸收、沉积和时间变化影响，一次低读数不能单独排除长期营养输入。但你们也不能反过来把富营养化当已证实。')
T('s6','user','所以结论应该是“西池表现出更浑浊、更强昼夜氧/pH波动和更多藻样细胞”，而原因待进一步研究。')
T('s6','assistant','这是和现有证据非常匹配的表达。')
# s7 展示与后续计划
T('s7','user','展示会上有人问：“西池下午氧更高，怎么还能说它状态可能有问题？”')
T('s7','assistant','因为单个下午高氧不代表全天都高。你们同日清晨测到西池约4 mg/L、下午约10.5 mg/L，波动本身就是重要信息。')
T('s7','user','还有人问为什么不把暴雨周作为异常点删掉。')
T('s7','assistant','因为那周仪器并没有坏，暴雨是真实生态事件。你们把它从“基线平均”中单列，但在时间序列里完整保留。')
T('s7','user','老师最喜欢我们没把三次仪器重复当三个独立样本。')
T('s7','assistant','这个区分很基础也很关键：重复读数能看仪器稳定性，但不能凭空增加空间样本数。')
T('s7','user','蜉蝣那条也保留了“先未鉴定，后老师确认”的记录。')
T('s7','assistant','这样读者知道分类结论是什么时候、凭什么升级的。')
T('s7','user','我们最后没有给两个池塘打“好/坏”总分。')
T('s7','assistant','这是合理的。你们测到的是一组不同维度的指标，不需要强行压成一个没有验证权重的分数。')
T('s7','user','后续如果还有时间，我们最想加叶绿素a和连续溶氧记录仪。')
T('s7','assistant','这两个都能直接补当前证据缺口：叶绿素帮助定量藻类生物量，连续溶氧能看到真正的日最低、最高和波动形状。具体实验仍按学校设备与规范进行。')
T('s7','user','还想在雨水沟做入流采样，看暴雨时到底带进什么。')
T('s7','assistant','那会更接近检验“沟口输入导致东池暴雨后浊度上升”的机制，但要在安全条件下采，暴雨期间不要冒险靠近急流。')
T('s7','user','这次项目让我发现，最难的不是把数字放进表，是别让结论跑到数字前面。')
T('s7','assistant','对。尤其生态系统变量很多，好的结论往往是把观察、机制假设和尚缺的证据同时说清楚。')
T('s7','user','数据归档里我保留原始仪器读数、技术重复、样点汇总、天气备注、暴雨标签、显微照片和分类修订。')
T('s7','assistant','这样以后即使换统计方法或新增指标，也能从原始层重新分析，而不是只剩一张最终平均表。')

c={s['session_id']:0 for s in sessions};events=[]
for i,(sid,role,content,source) in enumerate(turns,1):
 c[sid]+=1;t=base[sid]+timedelta(seconds=18*c[sid]);events.append({'event_id':f'e{i}','session_id':sid,'observed_time':t.isoformat(),'role':role,'source':source,'content':content,'source_event_time':None,'valid_at':None,'revision_of':None,'train_target':role=='assistant'})
def one(sub,role=None):
 h=[e for e in events if sub in e['content'] and (role is None or e['role']==role)]
 if len(h)!=1:raise RuntimeError((sub,len(h)))
 return h[0]['event_id']
for new,old in [('确认是蜉蝣若虫','未鉴定水生昆虫幼体'),('改成《校园两池塘春季水质与岸边生物的探索性比较》','《富营养化对校园池塘生态的影响》')]:
 n=one(new);o=one(old);events[int(n[1:])-1]['revision_of']=o
checks=[
{'target_event_id':one('技术重复，不是9个独立样本','assistant'),'support_event_ids':[one('每个点读三次','user')],'required_facts':['同一水样重复读数是技术重复','独立样本需来自独立位置或取样'],'forbidden_claims':['每池三个点各三读数等于9个独立空间样本']},
{'target_event_id':one('一次下午高氧不能排除夜间低氧','assistant'),'support_event_ids':[one('西池9.8、10.1、9.6','user')],'required_facts':['西池下午DO较高','日变化可能导致清晨更低'],'forbidden_claims':['下午高氧证明全天不缺氧']},
{'target_event_id':one('不要把它当普通周平均的一部分而不注明','assistant'),'support_event_ids':[one('前一天晚上下了很大一场雨','user')],'required_facts':['第四周为暴雨后条件','事件周与普通周条件不同'],'forbidden_claims':['因数字大就当测量错误删除']},
{'target_event_id':one('那会伪造独立性','assistant'),'support_event_ids':[one('三次技术读数全塞进去','user')],'required_facts':['技术重复不能膨胀独立样本量','固定位置跨周是重复时间测量'],'forbidden_claims':['靠技术重复提高n即可得到可靠显著性']},
{'target_event_id':one('没有定量叶绿素或细胞计数','assistant'),'support_event_ids':[one('能说西池“藻类更多”吗','user')],'required_facts':['有定性藻样细胞和绿水证据','缺少藻类生物量定量'],'forbidden_claims':['给出西池藻类是东池几倍的数值']}
]
feedback=[
{'action_event_id':one('尽量在相近时段采样','assistant'),'outcome_event_id':one('固定周日下午4点到5点','user'),'outcome_status':'success','scope':'周际水质比较的采样时段控制','basis':'六周固定下午窗口，另将清晨采样明确作为独立日变化实验'},
{'action_event_id':one('同一天清晨和下午都测','assistant'),'outcome_event_id':one('同日下午4:30再测','user'),'outcome_status':'success','scope':'西池溶氧和pH昼夜变化验证','basis':'同日清晨约4 mg/L与下午约10.5 mg/L形成直接时间对照'},
{'action_event_id':one('单独分析事件周','assistant'),'outcome_event_id':one('非暴雨周下午平均','user'),'outcome_status':'success','scope':'暴雨事件与平常状态分层分析','basis':'暴雨周保留在时间序列，同时基线统计明确排除事件周而非无痕删除'},
{'action_event_id':one('不确定就先拍照并标“未鉴定','assistant'),'outcome_event_id':one('确认是蜉蝣若虫','user'),'outcome_status':'success','scope':'底栖生物分类不确定性','basis':'先保留未鉴定状态，后由生物老师确认后再更新分类'}]
obj={'sample_id':SAMPLE_ID,'stream_id':'xm_stream_880034','language':'zh-CN','training_purpose':'memory_dialogue_sft','primary_type':'knowledge_use','scene':['池塘生态','水质监测','采样设计','溶解氧','底栖生物','相关与因果'],'sessions':sessions,'events':events,'checks':checks,'feedback_links':feedback}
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
