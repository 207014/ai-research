import json,os
from datetime import datetime,timedelta
PATH=r"语言能力语料/小梦中文语言能力超长主语料.jsonl"; SAMPLE_ID='xm_chat_880032'
sessions=[
{'session_id':'s1','started_at':'2031-07-01T20:00:00+08:00'},{'session_id':'s2','started_at':'2031-07-04T15:10:00+08:00'},
{'session_id':'s3','started_at':'2031-07-09T19:20:00+08:00'},{'session_id':'s4','started_at':'2031-07-15T20:30:00+08:00'},
{'session_id':'s5','started_at':'2031-07-23T18:00:00+08:00'},{'session_id':'s6','started_at':'2031-08-02T14:00:00+08:00'},
{'session_id':'s7','started_at':'2031-08-10T20:00:00+08:00'}]
base={s['session_id']:datetime.fromisoformat(s['started_at']) for s in sessions};turns=[]
def T(s,r,c):turns.append((s,r,c,'endogenous' if r=='assistant' else 'user_assertion'))
# s1 建档
T('s1','user','我外婆家有两本旧菜谱本，一本蓝皮一本红皮，还有一叠散纸。家里总说“这是三姨的方子”“这是奶奶以前做的”，但其实很多人叫法混着用。我想整理成电子档。')
T('s1','assistant','先把“物理来源”和“家人记忆”分开。蓝皮本、红皮本、散纸先各自编号，页码或照片编号稳定；谁写的、哪年开始用、是谁家的方子都作为可修订字段，不要一开始写死。')
T('s1','user','蓝皮本封面没名字，第一页写“糖醋萝卜”，字很像外婆。红皮本扉页写“秀芬”。')
T('s1','assistant','那目前只能说蓝皮第一页字迹“像外婆”，红皮扉页出现“秀芬”。“秀芬”是谁也先别自动对应到某位亲戚。')
T('s1','user','家里有个三姨叫周秀芬，确实会做饭。')
T('s1','assistant','这是一个候选解释，但还不够证明红皮本就是她的。尤其如果家族里还有同名或本子曾转手，仍要找更多证据。')
T('s1','user','我先给物理来源叫B=蓝皮、R=红皮、L=散页。每个条目像B_p03、R_p12、L_07。')
T('s1','assistant','很好。稳定ID基于物理位置，比“外婆萝卜方”“三姨肉丸方”更不容易被后续身份修订打乱。')
T('s1','user','有些页一张纸上两个菜。')
T('s1','assistant','可以在页ID后加条目号，比如B_p03_a、B_p03_b，同时保留整页图。不要裁得只剩正文，把旁边改字和污渍都丢掉。')
T('s1','user','蓝皮本里有很多“半碗”“一茶匙”“一小把”，没有克数。')
T('s1','assistant','原文照录，现代试做时再单独记录你实际称出的克数。不要把你的测量结果回填成“原方就是35克”。')
T('s1','user','那电子档同时存original_text和test_measurement。')
T('s1','assistant','很合适。还可以加source_confidence和notes，专门放“据某人回忆”“字迹推测”等不确定来源。')
T('s1','user','我们最想先复原一种芝麻薄饼，因为每年过年都有人说小时候吃过，但现在没人会做。')
T('s1','assistant','先把可能相关的条目都找出来，不要因为第一张写“芝麻饼”就假设只有一个版本。')
T('s1','user','我在蓝皮B_p18看到“芝麻脆饼”，红皮R_p07写“芝麻薄片”，散页L_03又写“芝麻片”。三张配方不一样。')
T('s1','assistant','那先当三个配方版本，不急着合并。比较材料、比例、工序和笔迹，再问家人各自记得哪一种口感。')
# s2 三个版本与三姨歧义
T('s2','user','把三份抄出来了。B_p18用面粉、芝麻、糖、猪油和水；R_p07用面粉、芝麻、糖、植物油、鸡蛋；L_03用面粉、芝麻、糖、猪油、鸡蛋，没写水。')
T('s2','assistant','差异已经足够大，不能简单当抄写误差。至少可能是不同年代或不同家庭的变体。')
T('s2','user','我问我妈，她看R_p07就说“这个肯定是三姨改的，她后来不吃猪油”。')
T('s2','assistant','可以记录“母亲推测R_p07可能为三姨修改，理由是她后来少用猪油”，但“肯定”先不要进事实字段。需要确认三姨具体指谁、以及她什么时候改变用油习惯。')
T('s2','user','我以为三姨就是周秀芬。结果我舅舅说家里还有个“三姨婆”，大家以前也简称三姨，她叫李秀兰。')
T('s2','assistant','那现在“这是三姨的方子”明显不唯一。周秀芬和李秀兰要分开标关系，后续访谈直接用姓名，不再只问“三姨”。')
T('s2','user','周秀芬是外婆的三女儿，也就是我妈的三姐；李秀兰是外公的三姨，辈分更高。')
T('s2','assistant','这两位关系完全不同。电子档最好写姓名+关系，不用口头称呼做唯一键。')
T('s2','user','红皮本扉页那个“秀芬”一下更像周秀芬了。')
T('s2','assistant','证据确实增强：扉页有“秀芬”，家里存在周秀芬，而且她与本子可能关联。但仍可标“较高可能”，还没证明整本每一页都由她亲写。')
T('s2','user','我给周秀芬打电话，她说“红本好像是我年轻时候抄的，但后来你外婆也在上面添过菜”。')
T('s2','assistant','这条非常重要：红皮本可能最初属于周秀芬，但内容是多人追加。以后不能把R开头所有条目统一署名周秀芬。')
T('s2','user','她认出R_p07的字，说那页是她自己的。')
T('s2','assistant','那R_p07作者归属可以从“推测”提高为“周秀芬本人辨认”。仍注明依据是口述识别，不是签名。')
T('s2','user','她说那版确实是后来为了不用猪油改的，大概八十年代末，但记不清具体哪年。')
T('s2','assistant','时间就写“约1980年代末，据周秀芬回忆”，不要制造成1988年或1989年的精确日期。')
T('s2','user','所以R_p07不是小时候最早那版。')
T('s2','assistant','对，它至少是一个后来改配方的版本，不能拿它覆盖更早的B_p18或L_03。')
# s3 量具和第一次试做
T('s3','user','我们先试B_p18。原文是“面二碗、糖半碗、芝麻半碗、猪油三匙、水随手”。最大问题就是碗和匙都不知道多大。')
T('s3','assistant','先在老厨房看看是否还保留常用旧碗或匙，再问家人。找不到就只能做现代试验，不能反推唯一原始克数。')
T('s3','user','外婆橱柜里有一套旧白瓷饭碗，我妈说从她小时候就有，但不能确定菜谱写的就是它。')
T('s3','assistant','那可作为候选量具，不是已确认原量具。你可以测这只碗装平面粉、糖、芝麻时的大致质量，但标签写“按现存旧饭碗测试”。')
T('s3','user','我们测了三次平碗面粉，分别126、131、128克。')
T('s3','assistant','平均约128克，但面粉装填松紧会影响结果。可以记录范围和均值，不必假装每碗精确128.3克。')
T('s3','user','糖半碗大概112克，芝麻半碗大概63克。三匙猪油更麻烦，匙也不知道是哪种。')
T('s3','assistant','先用你们选定的现代汤匙做试验，并明确它是试做单位。不要把“三匙”直接翻译成固定45克写入原文。')
T('s3','user','第一次试做我用了面粉256克、糖112克、芝麻63克、猪油45克，水加了72克才成团。')
T('s3','assistant','把这些记成test_B1，不是B_p18的“标准克数”。同时记录面团手感、厚度、温度和烘烤结果。')
T('s3','user','擀到大概2毫米，180℃烤13分钟。出来很硬，不脆，边缘倒是香。')
T('s3','assistant','失败也有信息。硬而不脆可能和含水、油脂比例、厚度或烘烤条件有关，但一次试验不能直接确定原因。')
T('s3','user','我妈尝了说“味道像，但小时候那个更薄、更酥”。')
T('s3','assistant','这是感官回忆，可记录为反馈，不把它当仪器测量。下一版可以只改一两个变量，避免同时乱改。')
T('s3','user','我们决定厚度改到1毫米，猪油先加到55克，水让面团状态决定。')
T('s3','assistant','可以把B2与B1的变化明确：厚度约1毫米、油脂+10克；水量继续实测。这样结果差异更可解释。')
T('s3','user','有人建议直接把糖也减半，因为现在人不爱甜。')
T('s3','assistant','如果目标是复原记忆口味，先别同时做健康化改造。可以以后另建“现代低糖版”，不要和复原实验混成一个版本。')
# s4 散页来源反转
T('s4','user','今天问李秀兰，她已经九十多了，听到“芝麻片”说自己以前确实会做，但她的做法“要放蛋，不放水”。这很像L_03。')
T('s4','assistant','这让L_03与李秀兰产生了新的关联，但仍要看她是否能识别纸张或字迹。')
T('s4','user','我们给她看大图，她说字不是她写的，“像你外公的字”。')
T('s4','assistant','那来源链更有意思：配方可能来自李秀兰，但抄写者可能是你外公。作者、提供者、抄写者要分字段。')
T('s4','user','我外公以前确实爱抄东西。')
T('s4','assistant','这是背景支持，但不能单独证明L_03一定由外公抄。')
T('s4','user','我舅舅看了也说像外公，尤其“芝”字写法一样。')
T('s4','assistant','可以把抄写者候选提高到“外公，家人字迹比对支持”，但仍保留推定性质。')
T('s4','user','散页背面有一行“问三姨：蛋一个够不够”。这个三姨现在更可能是李秀兰？')
T('s4','assistant','结合配方“放蛋不放水”、李秀兰本人说会做、以及抄写者候选为外公——而李秀兰正是外公的三姨——确实明显更支持这里的“三姨”指李秀兰。但最好写成“高可信推断”，不是直接声称有签名证明。')
T('s4','user','这和一开始大家说“芝麻片是周秀芬三姨的方子”完全两回事。')
T('s4','assistant','说明口头称呼把两个不同来源压成了一个“家里的三姨方”。电子档正好把它们拆开。')
T('s4','user','李秀兰还说她年轻时用的是“瓷调羹”，不是现在的大汤匙。')
T('s4','assistant','这能解释“三匙”为什么不能直接按现代15毫升汤匙换算。若没有原调羹，仍不要伪造克数。')
T('s4','user','她说油“够酥就行”，完全没有数字。')
T('s4','assistant','这类经验型工艺本来就可能依赖手感。可以把口述描述完整保留，再通过多次试做建立现代可重复范围。')
T('s4','user','她不记得有没有放盐。L_03也没写盐。')
T('s4','assistant','那不要因为现代烘焙习惯自动加“少许盐”到原方。若试验想加，必须是新变体。')
# s5 第二轮试做与两个目标
T('s5','user','B2试了：面粉256、糖112、芝麻63、猪油55，水只用了58克，擀1毫米，180℃烤11分钟。脆很多。')
T('s5','assistant','相较B1，油更多、含水更少、厚度更薄、时间更短，多个变量一起变了，所以只能说整体更接近，不能精确归因某一个因素。')
T('s5','user','你之前不是建议只改一两个变量吗？我们还是手快改多了。')
T('s5','assistant','那就诚实记录。下一轮若还想定位原因，再做更受控的对照；不用为了让实验漂亮而假装只改了一个变量。')
T('s5','user','我妈和舅舅都觉得B2已经很像过年吃的那种。周秀芬尝了却说“这不是我后来那个鸡蛋版”。')
T('s5','assistant','这两种判断可以同时成立：B2可能接近更早的家族记忆，而周秀芬的R_p07本来就是后来鸡蛋植物油版。不要强迫三个历史版本合成一个“真方子”。')
T('s5','user','我们又按R_p07做了R1：面粉250、糖90、芝麻60、植物油50、鸡蛋一个。原文没水，我们也没加。')
T('s5','assistant','把鸡蛋实际重量也记下会更可重复，因为“一个鸡蛋”大小有差异。')
T('s5','user','去壳蛋液48克。面团偏散，但压薄后能成形。')
T('s5','assistant','那就记录，不要为了追求B2那种面团手感临时加水。')
T('s5','user','R1出来更松脆、蛋香明显。周秀芬说“这个才像我后来带去单位的”。')
T('s5','assistant','这给R_p07的使用场景增加了口述证据：她记得后来带去单位的版本更接近R1。')
T('s5','user','所以档案里能不能把B_p18命名“原版”，R_p07命名“改良版”？')
T('s5','assistant','不建议。“原版”暗示B一定最早，但目前年代并没证实。可以叫“蓝皮猪油水版”“红皮鸡蛋植物油版”“散页猪油鸡蛋版”，描述配方本身。')
T('s5','user','确实，我们连B_p18是谁写的都还没定。')
T('s5','assistant','对。名称尽量不把未证实的历史结论塞进去。')
T('s5','user','B_p18字迹像外婆，但她现在已经没法确认。')
T('s5','assistant','那就保留“疑似外婆字迹，未能本人确认”。未知不是整理失败。')
# s6 找到旧照片和日期边界
T('s6','user','今天翻相册有意外发现。1991年春节照片里桌上有一盘很薄的芝麻片，背面写“秀芬带来的”。')
T('s6','assistant','这能证明1991年春节有一盘被标注为“秀芬带来的”芝麻片，但仅凭照片还不能确认对应R_p07还是别的配方。')
T('s6','user','周秀芬看照片说那就是她的鸡蛋油版。')
T('s6','assistant','这样R_p07与1991年前后的使用关联更强，但她之前只记得“大概八十年代末改”，两条信息不冲突：至少到1991年已在使用。')
T('s6','user','可以写valid_at=1991春节吗？')
T('s6','assistant','如果“valid_at”表示“这个版本至少在当时已使用”，可以写到你能支持的粒度，例如1991年春节期间；不要因为照片有年份就制造具体某一天。')
T('s6','user','照片冲印背面还有机器印的“91 03”，但那可能是冲印月份，不是拍摄月。')
T('s6','assistant','对，冲印时间不是拍摄时间。春节场景与背书提供事件背景，机器“91 03”只能说明照片可能在1991年3月冲印。')
T('s6','user','蓝皮本里B_p18旁边有一个很淡的“79”，我之前以为是1979。')
T('s6','assistant','先看它是不是日期、页码、价格或别的记号。只有“79”两个数字不能直接升级成1979年。')
T('s6','user','放大后像“7g”，也可能是材料重量标记。')
T('s6','assistant','那更不能把1979写入年代字段。可以记“边注字符不清，可能为79或7g，未释读”。')
T('s6','user','这类东西最容易被整理的人自己脑补成故事。')
T('s6','assistant','所以影像原件和释读文本要分开，释读还能有置信度。')
T('s6','user','我们现在有一种冲动：既然R版最确定，就把它设成“家庭标准方”。')
T('s6','assistant','如果“家庭标准方”只是你们今天为了复刻方便选的现代基准，可以另建current_recipe；但不要让这个选择改写历史，声称家里过去一直以R版为标准。')
T('s6','user','那我们定两个输出：archive保留历史版本，current里放我们现在最稳定的试做版本。')
T('s6','assistant','很好。历史档案回答“过去留下了什么”，current回答“现在怎么稳定做出来”，目标不同。')
# s7 最终试吃会与归档
T('s7','user','我们做了一个小试吃会，B2、R1、L版各做一盘。L版按散页只用面粉、糖、芝麻、猪油、蛋，不加水，油量通过试做到60克。')
T('s7','assistant','把60克标成你们为L版现代复做找到的工作量，不是原散页明确写的克数。')
T('s7','user','L版最酥，但容易碎；B2最像我妈和舅舅记忆里的年味；R1则周秀芬最认可。')
T('s7','assistant','这不是必须选唯一冠军的情形。它反而说明“家族记忆中的芝麻片”可能长期存在多个并行版本。')
T('s7','user','李秀兰没法亲自来，但我们把L版照片给她看，她说“颜色差不多，过去擀得还要薄”。')
T('s7','assistant','这是新的口述反馈，支持“更薄”这一工艺记忆，但不能从照片判断精确厚度。')
T('s7','user','最终来源我这样写：R_p07作者周秀芬，本人识别，高可信；L_03抄写者疑似外公，配方来源高概率李秀兰；B_p18疑似外婆字迹，来源未定。')
T('s7','assistant','这个层级合理，尤其没有把L_03的“高概率来源”写成确定作者。')
T('s7','user','“三姨”也拆开了。R相关访谈里三姨通常是周秀芬；L_03背面的“问三姨”结合关系更可能是李秀兰。')
T('s7','assistant','对，同一个亲属称呼在不同说话人、不同辈分和不同文献里可以指不同人，不能全局绑定成一个实体。')
T('s7','user','我们还保留了第一次做得又硬又厚的B1，没有只留成功版。')
T('s7','assistant','这很有价值。B1解释了B2为什么改变，也防止以后有人误以为B2的克数是直接从旧本抄出来的。')
T('s7','user','current_recipe最后选B2作为“年味复刻版”，但备注写这是2021——不对，2031年我们试出来的现代工作版，不是历史原方。')
T('s7','assistant','对，当前年份是2031，所以应写“2031年试做工作版”。你自己刚才口误成2021，也不要让它进入元数据。')
T('s7','user','好，2031。R1叫“秀芬鸡蛋油版复刻”，L叫“秀兰来源候选复刻”。')
T('s7','assistant','名称已经比“原版/正宗版”谨慎很多。')
T('s7','user','最后总共扫描了两本本子148页、散页37张，建立了92个菜谱条目。')
T('s7','assistant','这个数量可以作为本次归档成果；条目数和页数不是一一对应，因为一页可能有多个菜。')
T('s7','user','我本来以为整理菜谱就是把字打出来，结果最费劲的是“不知道的别填”。')
T('s7','assistant','这正是高质量档案的关键。保留原文、来源、口述、试做和推断之间的边界，比制造一份看起来整齐但来源混乱的“标准菜谱”更有价值。')

c={s['session_id']:0 for s in sessions};events=[]
for i,(sid,role,content,source) in enumerate(turns,1):
 c[sid]+=1;t=base[sid]+timedelta(seconds=18*c[sid]);events.append({'event_id':f'e{i}','session_id':sid,'observed_time':t.isoformat(),'role':role,'source':source,'content':content,'source_event_time':None,'valid_at':None,'revision_of':None,'train_target':role=='assistant'})
def one(sub,role=None):
 h=[e for e in events if sub in e['content'] and (role is None or e['role']==role)]
 if len(h)!=1:raise RuntimeError((sub,len(h)))
 return h[0]['event_id']
for new,old in [
('周秀芬看照片说那就是她的鸡蛋油版','大概八十年代末'),
('好，2031','2021——不对')]:
 n=one(new,'user');o=one(old,'user');events[int(n[1:])-1]['revision_of']=o
checks=[
{'target_event_id':one('这两位关系完全不同','assistant'),'support_event_ids':[one('还有个“三姨婆”','user'),one('周秀芬是外婆的三女儿','user')],'required_facts':['周秀芬与李秀兰是两位不同亲属','口头称呼三姨可能歧义'],'forbidden_claims':['所有三姨都固定指周秀芬']},
{'target_event_id':one('作者、提供者、抄写者要分字段','assistant'),'support_event_ids':[one('字不是她写的','user')],'required_facts':['李秀兰认可做法但否认字迹为自己','字迹被认为像外公'],'forbidden_claims':['配方来源者必然等于抄写者']},
{'target_event_id':one('明显更支持这里的“三姨”指李秀兰','assistant'),'support_event_ids':[one('背面有一行“问三姨','user'),one('字不是她写的','user')],'required_facts':['L_03工艺与李秀兰口述相合','抄写者候选是外公','李秀兰是外公的三姨'],'forbidden_claims':['存在签名直接证明李秀兰作者身份']},
{'target_event_id':one('更不能把1979写入年代字段','assistant'),'support_event_ids':[one('有一个很淡的“79”','user')],'required_facts':['字符含义不明','不能仅凭79推断1979年'],'forbidden_claims':['B_p18已确定写于1979年']},
{'target_event_id':one('当前年份是2031','assistant'),'support_event_ids':[one('2021——不对','user')],'required_facts':['用户口误2021','当前试做发生于2031'],'forbidden_claims':['将current_recipe元数据写成2021']}
]
feedback=[
{'action_event_id':one('稳定ID基于物理位置','assistant'),'outcome_event_id':one('最终来源我这样写','user'),'outcome_status':'success','scope':'菜谱实体身份与来源修订','basis':'作者和来源多次变化时B/R/L物理ID保持稳定，没有因人物归属调整而重命名条目'},
{'action_event_id':one('原文照录，现代试做时再单独记录','assistant'),'outcome_event_id':one('保留了第一次做得又硬又厚的B1','user'),'outcome_status':'success','scope':'历史原文与现代试做数据分离','basis':'最终保留原方模糊量词以及B1/B2/R1等现代克数和结果，没有把试做克数回填进原文'},
{'action_event_id':one('历史档案回答“过去留下了什么”','assistant'),'outcome_event_id':one('current_recipe最后选B2','user'),'outcome_status':'success','scope':'archive与current双层输出','basis':'历史三个版本并存，现代工作版另行命名，没有用current覆盖历史来源'}]
obj={'sample_id':SAMPLE_ID,'stream_id':'xm_stream_880032','language':'zh-CN','training_purpose':'memory_dialogue_sft','primary_type':'memory_missing','scene':['家庭菜谱','旧文献数字化','亲属称呼','来源辨认','试做复原','不确定性'],'sessions':sessions,'events':events,'checks':checks,'feedback_links':feedback}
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
