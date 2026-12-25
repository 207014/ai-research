import json,os
from datetime import datetime,timedelta
PATH=r"语言能力语料/小梦中文语言能力超长主语料.jsonl"; SAMPLE_ID='xm_chat_880036'
sessions=[
{'session_id':'s1','started_at':'2032-06-03T19:00:00+08:00'},{'session_id':'s2','started_at':'2032-06-07T17:30:00+08:00'},
{'session_id':'s3','started_at':'2032-06-12T20:00:00+08:00'},{'session_id':'s4','started_at':'2032-06-18T18:40:00+08:00'},
{'session_id':'s5','started_at':'2032-06-24T20:10:00+08:00'},{'session_id':'s6','started_at':'2032-06-29T16:00:00+08:00'},
{'session_id':'s7','started_at':'2032-07-05T19:30:00+08:00'}]
base={s['session_id']:datetime.fromisoformat(s['started_at']) for s in sessions};turns=[]
def T(s,r,c):turns.append((s,r,c,'endogenous' if r=='assistant' else 'user_assertion'))
# s1 选题与授权
T('s1','user','我们新闻社想做一期校园播客，主题是“夜里还在学校工作的人”。准备采访保安、清洁人员、实验室管理员和晚班食堂师傅。')
T('s1','assistant','先把采访同意和发布同意拆开。有人可能愿意聊天但不愿公开声音，也可能只允许匿名文字引用。每位受访者单独记录边界。')
T('s1','user','我们原来想开录音以后再问“介意吗”，是不是太晚？')
T('s1','assistant','最好录音前说明用途、可能公开的平台、是否会剪辑，并得到明确同意。若要把同意本身录下来，可以在先口头确认后再录一段正式确认。')
T('s1','user','保安刘师傅愿意实名和原声；清洁员黄姨愿意原声但只写“清洁员黄阿姨”，不放全名；实验室管理员赵老师愿意实名；食堂师傅还没问。')
T('s1','assistant','把这三个人的展示边界分别写清，不要因为同一期节目就统一成一种授权。')
T('s1','user','采访问题我列了二十多个，怕冷场。')
T('s1','assistant','可以准备多，但真正问时先从开放问题开始，例如“夜班通常从几点开始”“最忙的时候是什么样”。避免连续二十问像审讯。')
T('s1','user','有一题是“夜班是不是很孤独”，是不是有点带答案？')
T('s1','assistant','是。可以改成“夜班时你通常是什么感受”或“和白班最大的不同是什么”，让对方自己定义。')
T('s1','user','我们还想用学校广播里的钟声做片头，很有校园感。')
T('s1','assistant','先确认那段录音的使用权。你们自己在公共空间录到环境钟声，与直接拿学校广播文件或别人制作的音频，权利基础可能不同。')
T('s1','user','那我们自己现场录环境声。')
T('s1','assistant','也注意不要把路人的私密对话清晰录进去。环境声可以选相对空的时段。')
T('s1','user','设备只有两支便携录音笔和两个领夹麦。')
T('s1','assistant','足够。采访前做增益和监听测试，宁可留一点峰值余量，也别让大笑或突然提高音量直接削波。')
T('s1','user','我总觉得波形越大声音越好。')
T('s1','assistant','不是。数字录音一旦超过可记录上限会削波失真，后期很难恢复。录得太小也会提高噪声，所以目标是稳定、不过载。')
# s2 第一轮采访与录音事故
T('s2','user','今天先采访刘师傅。测试时峰值大概-12 dBFS，正式聊起来他一笑突然顶到0，有两处爆了。')
T('s2','assistant','这说明测试音量没有覆盖真实动态。后面可以把增益再低一点，现场监听时看到接近0就及时调整。两处已经削波的片段尽量不用关键内容承载。')
T('s2','user','幸好第二支录音笔放桌上做备份，那两处没爆，只是环境声更大。')
T('s2','assistant','双机备份起作用了。剪辑时可以在爆音处切到备份轨，但要注意音色变化别太突兀。')
T('s2','user','他说一句“我十一点以后反而最忙”，听起来很有反差。')
T('s2','assistant','先别只截这一句。看前后文“忙”的是什么，避免把他说的巡楼、关门、处理临时情况剪成某种夸张故事。')
T('s2','user','上下文是十点半学生集中离开，十一点后要逐层检查门窗、处理忘拿东西的人。')
T('s2','assistant','那保留一两句上下文，听众就知道“最忙”指收尾巡检，不是夜里突发事件特别多。')
T('s2','user','我们问他最害怕什么，他说“最怕报警器误报，半夜响一栋楼都得查”。')
T('s2','assistant','如果要用，确认他不是在透露具体安防漏洞。可以聚焦工作压力，不要追问能被利用的巡查死角或响应细节。')
T('s2','user','这点我们没想到，后面不问路线和摄像头位置了。')
T('s2','assistant','对，主题是人的工作，不需要为了细节暴露安全信息。')
T('s2','user','黄阿姨那场录得更糟，食堂抽风机隔墙一直低频轰。')
T('s2','assistant','先判断能否换位置或等噪声停，不要指望后期“降噪”解决一切。重度降噪会伤语音。')
T('s2','user','我们后来挪到楼梯间，安静很多，又重新问了核心问题。')
T('s2','assistant','那就把第一段当备份，优先用楼梯间重录。注意同一个回答如果重问后措辞不同，不能拼成一句她从未连续说过的话。')
T('s2','user','她说希望节目里别提她具体负责哪一栋楼。')
T('s2','assistant','这是对既有授权的进一步收窄：仍可用原声和“清洁员黄阿姨”称呼，但去掉具体楼栋。')
# s3 转写与事实核对
T('s3','user','自动转写把刘师傅一句“每晚巡三栋楼”识别成“每晚巡三十栋楼”，差得离谱。')
T('s3','assistant','所以转写稿只能当辅助索引，关键数字、人名和引用必须回听原音。三栋和三十栋这种错误会直接改变事实。')
T('s3','user','我们还发现黄阿姨说的是“十点多开始收最后一轮垃圾”，转写成“十点开始”。')
T('s3','assistant','“十点多”不要擅自精确成10:00。若节目不需要分钟级时间，保留她的模糊表达反而更忠实。')
T('s3','user','赵老师采访里提到实验室“有些设备晚上也要连续跑”，我们想配成“实验24小时不停”。')
T('s3','assistant','这会把“有些设备连续运行”扩大成“整个实验24小时不停”。除非他明确说所有实验都这样，否则不要升级。')
T('s3','user','他实际举例是一个培养箱和一台数据记录电脑。')
T('s3','assistant','那可以说“部分设备需要连续运行，例如培养箱和记录电脑”，范围准确很多。')
T('s3','user','我们准备把采访中的事实逐条发给受访者确认，整段音频也发吗？')
T('s3','assistant','不一定要让受访者审批整期编辑，否则会变成共同编审。可以把姓名、职位、数字、可能敏感的事实和关键直接引语发回核对。')
T('s3','user','刘师傅回说他不是“保安队长”，只是当班负责人之一。我们之前主持稿写错了。')
T('s3','assistant','那职位必须改成他确认的表述。不要因为“队长”更好听就保留。')
T('s3','user','赵老师说“实验室管理员”也不准确，他正式岗位是“实验技术员”。')
T('s3','assistant','同样修订。节目中的职业身份最好以本人或学校正式称谓为准。')
T('s3','user','黄阿姨看了引用，说“我不是说夜班最累，我说的是冬天拖地最累”。')
T('s3','assistant','那说明剪辑上下文可能让含义偏了。应回听原音，把“冬天拖地最累”的条件保留，不能概括成她认为整个夜班最累。')
T('s3','user','我们先前标题卡想写“夜班最累的人们”，看来也很预设。')
T('s3','assistant','是，既替所有受访者定义了“最累”，又容易消费他们。可以用更描述性的标题。')
# s4 食堂采访与匿名边界
T('s4','user','食堂终于同意采访一位师傅，但他只愿意匿名，声音也要处理，不想同事一听就认出来。')
T('s4','assistant','那要评估“变声”是否真的足够匿名。口音、经历、岗位细节也可能识别身份。最稳的是减少可识别细节，必要时由主持人转述而不是直接放原声。')
T('s4','user','他同意我们写“晚班食堂工作人员”，不用年龄、不说具体窗口，关键引语可以由主持人念。')
T('s4','assistant','这个边界清楚多了。保留原录音仅作内部核对，公开版用转述。')
T('s4','user','他说夜里十一点还有人来问能不能买饭，其实食堂十点已经结束售卖。')
T('s4','assistant','如果节目里用这点，别剪成“食堂拒绝夜里学生吃饭”的对立叙事。它描述的是营业结束后仍有人询问。')
T('s4','user','他还抱怨“有些学生把盘子放桌上就走”，我们觉得很有戏。')
T('s4','assistant','可以保留，但注意这是一位员工的经验观察，不是全体学生的统计结论。主持词用“他提到有时会遇到……”更准确。')
T('s4','user','我们想加一段“夜晚校园其实由隐形劳动支撑”。')
T('s4','assistant','这是你们的编辑观点，可以放结尾，但别把受访者的话硬剪成证明你们预设主题。让不同工作经验保留差异。')
T('s4','user','标题改成《十一点以后》。')
T('s4','assistant','比“夜班最累的人们”中性，也和刘师傅那句形成呼应。')
T('s4','user','但食堂十点就结束售卖，黄阿姨也不一定工作到十一点。')
T('s4','assistant','标题是象征性时间可以，但开头别说“四个人都在十一点后工作”。若事实不是这样，就不要为标题改事实。')
T('s4','user','我们最后开场写“当大多数课程结束以后，校园还有另一套节奏”。')
T('s4','assistant','这个范围更稳，也能覆盖不同班次。')
# s5 剪辑、音乐与叙事
T('s5','user','粗剪有52分钟，目标20分钟。剪短后最怕把话剪歪。')
T('s5','assistant','删冗余优先，删逻辑连接最谨慎。每次把两段不相邻的话拼接时，听一下是否创造了原本没有的因果、时间顺序或情绪。')
T('s5','user','有个地方刘师傅先说“有时挺安静”，十分钟后又说“最怕报警器误报”。我们拼在一起听起来像“安静所以害怕”。')
T('s5','assistant','那就是新造出的因果，应拆开或用主持过渡说明它们来自不同问题。')
T('s5','user','背景音乐我们找到一个标“免费可商用”的网站下载。')
T('s5','assistant','别只看下载按钮。保存具体授权文本、作者和下载日期，确认是否要求署名、是否允许剪辑、是否真的覆盖播客发布。')
T('s5','user','查了，音乐是CC BY 4.0，需要署名。')
T('s5','assistant','那在节目说明和片尾按要求署名即可，同时保存授权页面证据。')
T('s5','user','另一个音效网站只写“free”，没有明确许可证。')
T('s5','assistant','那就别把“free”自动理解成可公开使用。换成许可明确的素材或自己录。')
T('s5','user','我们自己录了关灯、钥匙、推车轮子和远处篮球声。')
T('s5','assistant','这些现场声更贴主题，也减少授权不确定性。仍要避免把清晰可识别的私人谈话带进环境声。')
T('s5','user','剪完22分钟。响度上不同采访差很多，黄阿姨那段特别轻。')
T('s5','assistant','先做合理的语音电平和响度统一，不要只把最轻段暴力放大到噪声一起上来。可以适度压缩和自动化增益，但保留自然动态。')
T('s5','user','我们用耳机听还行，手机外放黄阿姨有几句听不清。')
T('s5','assistant','那就在常见播放设备上复听，必要时对那几句做更温和的局部提升或换用更干净的重录段。')
T('s5','user','最后压到20分48秒。')
T('s5','assistant','时长达标不等于完成，下一步做事实核对、授权边界和技术质检三张清单。')
# s6 发布前核对与一次迟到更正
T('s6','user','发布前刘师傅突然发消息，说“三栋楼”其实是他常规负责范围，遇到替班可能不止三栋。他怕节目听起来像每晚永远固定三栋。')
T('s6','assistant','那就把主持词从“他每晚巡三栋楼”改成“他常规班次负责三栋楼，替班时范围会变化”。原采访的数字没错，但适用条件被补充了。')
T('s6','user','这算事实更正还是补充？')
T('s6','assistant','更像条件补充：原“三栋”在常规班次成立，只是不能泛化到所有夜班。版本记录里可以注明范围澄清。')
T('s6','user','赵老师确认所有直接引语都没问题，但要求删掉一个学生项目名称，因为项目还没公开。')
T('s6','assistant','按他的受限信息要求删，保留成“一个正在进行的学生项目”即可，不影响核心内容。')
T('s6','user','黄阿姨说她不想让节目说明里出现采访日期，怕别人推班次。')
T('s6','assistant','那公开说明不写具体采访日期；内部档案仍可保存实际录制时间。公开元数据和内部 provenance 可以不同。')
T('s6','user','匿名食堂师傅那段主持人转述，我们也把“十一点还有人来”改成“营业结束后有时仍有人来询问”。')
T('s6','assistant','这样避免标题时间反过来绑架事实。')
T('s6','user','发布前检查还发现片尾音乐署名把作者名拼错一个字母。')
T('s6','assistant','这也要修。授权要求署名时，姓名和许可链接信息都应准确。')
T('s6','user','我们定稿文件叫episode01_master_v5.wav，不叫final_final。')
T('s6','assistant','版本名清楚就好，同时保存发布用压缩文件与无损母版的对应关系。')
T('s6','user','节目定周五18:00发布。')
T('s6','assistant','这是计划发布时间，真正上线后再记录平台可见时间。')
T('s6','user','实际17:58上传完成，平台18:03才公开可见。')
T('s6','assistant','那内部上传完成17:58，公众可见18:03。若做时间线，发布事件以18:03更符合听众视角。')
# s7 发布后反馈与勘误
T('s7','user','节目发布后第一天播放量不高，但反馈挺认真。有人留言说我们把“实验技术员”片尾文字又写成“实验室管理员”了。音频里是对的。')
T('s7','assistant','这是公开元数据/字幕层面的事实错误。直接更正片尾文字和节目说明，并留一条更新记录，不需要把整期音频重做。')
T('s7','user','我们18:40改了平台说明，视频版片尾要重新导出，19:25换上。')
T('s7','assistant','可以记录两种载体的更正时间不同：说明18:40修，视频版19:25替换。')
T('s7','user','还有人问黄阿姨是谁，我们没有回答具体姓名和楼栋。')
T('s7','assistant','符合她的授权边界。听众好奇不构成扩大披露的理由。')
T('s7','user','刘师傅听完说“你们没把报警器那段剪得像鬼故事，这点挺好”。')
T('s7','assistant','这说明上下文处理没有把工作压力娱乐化。')
T('s7','user','匿名食堂工作人员也通过联系人说转述没问题。')
T('s7','assistant','那匿名方案实际可用，同时没有公开可识别声纹。')
T('s7','user','我们复盘发现最危险的不是设备差，而是剪辑能把一句真话变成一个假的因果。')
T('s7','assistant','对。媒体事实错误不只来自“数字写错”，也来自删掉条件、拼接时间和扩大范围。')
T('s7','user','自动转写“三栋→三十栋”也很典型。')
T('s7','assistant','所以关键事实回听原音是必要步骤，转写模型只是索引工具。')
T('s7','user','下期我们想把“事实核对表”做成固定模板：姓名身份、数字时间、直接引语、授权限制、素材许可。')
T('s7','assistant','这个模板能把本期教训转成可复用流程。')
T('s7','user','最终归档有原始录音、备份轨、转写稿、逐条核对表、授权备注、音乐许可截图、剪辑工程、母版和勘误记录。')
T('s7','assistant','这样以后任何争议都能回到原音和版本链，而不是只剩发布成品。')
T('s7','user','标题《十一点以后》最后保留，但节目里没有说所有人都十一点后工作。')
T('s7','assistant','标题可以有文学性，只要正文不因此篡改事实范围。')
T('s7','user','这期之后我对“真实采访”四个字谨慎多了。')
T('s7','assistant','真实不是录音键一按就自动产生；同意、上下文、转写、剪辑、核对和更正共同决定成品是否忠实。')

c={s['session_id']:0 for s in sessions};events=[]
for i,(sid,role,content,source) in enumerate(turns,1):
 c[sid]+=1;t=base[sid]+timedelta(seconds=18*c[sid]);events.append({'event_id':f'e{i}','session_id':sid,'observed_time':t.isoformat(),'role':role,'source':source,'content':content,'source_event_time':None,'valid_at':None,'revision_of':None,'train_target':role=='assistant'})
def one(sub,role=None):
 h=[e for e in events if sub in e['content'] and (role is None or e['role']==role)]
 if len(h)!=1:raise RuntimeError((sub,len(h)))
 return h[0]['event_id']
for new,old in [
('正式岗位是“实验技术员”','清洁人员、实验室管理员和晚班食堂师傅'),
('三栋楼”其实是他常规负责范围','自动转写把刘师傅一句“每晚巡三栋楼”')]:
 n=one(new,'user');o=one(old);events[int(n[1:])-1]['revision_of']=o
checks=[
{'target_event_id':one('转写稿只能当辅助索引','assistant'),'support_event_ids':[one('识别成“每晚巡三十栋楼”','user')],'required_facts':['原音为三栋楼','自动转写错误为三十栋楼','关键数字需回听原音'],'forbidden_claims':['自动转写可直接作为最终事实稿']},
{'target_event_id':one('这会把“有些设备连续运行”扩大','assistant'),'support_event_ids':[one('有些设备晚上也要连续跑','user')],'required_facts':['只有部分设备连续运行','不能扩成所有实验24小时不停'],'forbidden_claims':['整个实验室24小时所有设备不停']},
{'target_event_id':one('不准确，他正式岗位是“实验技术员”','assistant') if False else one('同样修订','assistant'),'support_event_ids':[one('正式岗位是“实验技术员”','user')],'required_facts':['赵老师正式岗位为实验技术员'],'forbidden_claims':['继续称实验室管理员为正式职称']},
{'target_event_id':one('更像条件补充','assistant'),'support_event_ids':[one('常规负责范围','user')],'required_facts':['三栋适用于常规班次','替班时范围可能变化'],'forbidden_claims':['每次夜班永远固定三栋']},
{'target_event_id':one('公开元数据/字幕层面的事实错误','assistant'),'support_event_ids':[one('片尾文字又写成“实验室管理员”','user')],'required_facts':['音频身份正确','片尾文字错误','需要公开更正'],'forbidden_claims':['因为音频正确所以无需修片尾']}
]
feedback=[
{'action_event_id':one('关键数字、人名和引用必须回听原音','assistant'),'outcome_event_id':one('事实核对表','user'),'outcome_status':'success','scope':'播客事实核对流程','basis':'三栋/三十栋、职位和引语条件等问题促成固定核对模板'},
{'action_event_id':one('保存具体授权文本','assistant'),'outcome_event_id':one('音乐许可截图','user'),'outcome_status':'success','scope':'播客背景音乐许可留档','basis':'最终归档保存CC BY授权证据并正确署名'},
{'action_event_id':one('公开说明不写具体采访日期','assistant'),'outcome_event_id':one('没有回答具体姓名和楼栋','user'),'outcome_status':'success','scope':'受访者隐私边界','basis':'发布后面对听众追问仍未扩大黄阿姨身份和工作地点披露'}]
obj={'sample_id':SAMPLE_ID,'stream_id':'xm_stream_880036','language':'zh-CN','training_purpose':'memory_dialogue_sft','primary_type':'fact_update','scene':['校园播客','采访','录音','转写','事实核对','发布勘误'],'sessions':sessions,'events':events,'checks':checks,'feedback_links':feedback}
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
