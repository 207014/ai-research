import json,os
from datetime import datetime,timedelta
PATH=r"语言能力语料/小梦中文语言能力超长主语料.jsonl"; SAMPLE_ID='xm_chat_880033'
sessions=[
{'session_id':'s1','started_at':'2031-09-03T19:30:00+08:00'},{'session_id':'s2','started_at':'2031-09-10T18:20:00+08:00'},
{'session_id':'s3','started_at':'2031-09-20T16:00:00+08:00'},{'session_id':'s4','started_at':'2031-10-02T20:10:00+08:00'},
{'session_id':'s5','started_at':'2031-10-18T15:40:00+08:00'},{'session_id':'s6','started_at':'2031-11-05T19:00:00+08:00'},
{'session_id':'s7','started_at':'2031-11-20T20:00:00+08:00'}]
base={s['session_id']:datetime.fromisoformat(s['started_at']) for s in sessions};turns=[]
def T(s,r,c):turns.append((s,r,c,'endogenous' if r=='assistant' else 'user_assertion'))
# s1 起步
T('s1','user','我借到一台入门相机，想认真学三个月，不是只拍“背景虚化的人像”。最后学校走廊有一面墙可以做十几张的小展。')
T('s1','assistant','那给自己一个具体项目比漫无目的练参数更有效。比如三个月拍“晚自习以后校园里还亮着的地方”，同时练曝光、运动、颜色和叙事。')
T('s1','user','相机是APS-C，套头18-55mm。朋友一上来就叫我全用M档。')
T('s1','assistant','M档只是控制方式，不是水平证明。学习时可以用光圈优先理解景深，用快门优先理解运动，再在需要固定曝光时用M档。核心是知道相机为什么得到这个结果。')
T('s1','user','我最混乱的是光圈数字。f/4为什么比f/8“大”？')
T('s1','assistant','因为f数是焦距与有效孔径的比值，数值越小通常代表开口越大、进光更多。先记效果：同条件下f/4比f/8进光多、景深通常更浅。')
T('s1','user','ISO是不是越低画质越好，所以永远100？')
T('s1','assistant','低ISO通常有更好的噪声和动态范围表现，但如果为了ISO100把快门拖到手持抖糊，整体反而更差。ISO是曝光决策的一部分，不是道德分数。')
T('s1','user','我今晚在宿舍拍书桌，1/15秒、f/5.6、ISO100，照片看着很糊。')
T('s1','assistant','如果主体没动而整体都糊，手持1/15秒很可能是相机抖动。可以提高ISO换更快快门，或者稳定支撑并用延时/遥控。')
T('s1','user','我把ISO拉到800，快门到1/100，清楚多了，但放大有颗粒。')
T('s1','assistant','这就是现实权衡：一点噪声通常比不可逆的抖动模糊更容易接受。不要只在100%放大里评价照片。')
T('s1','user','我决定每次练习都记一两张失败片，不只留成功的。')
T('s1','assistant','很好。失败片最好注明你当时以为会怎样、实际哪里错，这比只背参数更容易形成经验。')
T('s1','user','项目先叫《熄灯以后》，不一定最终用这个名字。')
T('s1','assistant','先作为工作标题，三个月后内容如果变了再改。')
# s2 焦距与透视
T('s2','user','这周我一直在18mm和55mm之间切。55mm拍人脸好像“更好看”，是不是长焦会把脸压扁？')
T('s2','assistant','更准确地说，透视主要由拍摄距离决定。用55mm为了拍到相同构图，你通常站得更远，近远比例变化，所以脸部看起来更平。不是焦距凭空把空间压扁。')
T('s2','user','那我站同一个位置，18和55拍两张，再把18那张裁成一样的范围，透视应该接近？')
T('s2','assistant','对，只要相机位置不变，几何透视基本一致；差异会更多来自分辨率、镜头特性和景深等。这个实验很适合理解“焦距”和“位置”别混。')
T('s2','user','我试了，果然建筑柱子的相对大小差不多。')
T('s2','assistant','这比一句“长焦压缩”更能建立正确直觉。')
T('s2','user','拍走廊时18mm很容易把垂直线拍歪。')
T('s2','assistant','如果相机向上或向下倾，平行垂直线会在画面里汇聚。可以尽量保持相机水平、后期做有限透视校正，或把这种汇聚当作构图选择。')
T('s2','user','我之前以为是镜头畸变。')
T('s2','assistant','镜头畸变和透视汇聚不是同一件事。畸变跟镜头成像有关，透视则来自相机位置和方向。')
T('s2','user','我开始拍图书馆闭馆后保洁阿姨推车经过长廊，想让人有一点拖影。')
T('s2','assistant','那可以主动试几个快门，比如1/15、1/30、1/60，保持机位相近，看人物移动速度下拖影差别。')
T('s2','user','1/15人几乎成一团，1/30轮廓还在，1/60比较像普通抓拍。我喜欢1/30。')
T('s2','assistant','那就记住“在这类步行速度和焦段下，你喜欢1/30的效果”，不要把1/30变成所有运动题材的万能值。')
T('s2','user','保洁阿姨同意我拍，但不想正脸出现在展览里。')
T('s2','assistant','那拍摄同意和公开展示边界要分开。选片时只用她允许的背影、远景或无法识别的画面，或者再单独确认具体照片。')
T('s2','user','我记在项目笔记里：可拍，不公开正脸。')
T('s2','assistant','很好，后面选片时不要只凭“她当时让我拍”来扩大授权。')
# s3 对焦与夜拍失败
T('s3','user','第三周翻车了。拍篮球场夜间训练，我用单次对焦，很多张焦点都留在运动员刚才的位置。')
T('s3','assistant','移动主体更适合连续自动对焦，让相机持续更新距离；同时要给快门足够快。你这次失败可能同时有对焦和运动模糊两种来源。')
T('s3','user','有些照片球员脸糊，背景广告牌却很清楚。')
T('s3','assistant','这种更像对焦没跟上；如果背景和人一起沿运动方向拖，那才更像快门造成的整体运动模糊。')
T('s3','user','我第二天改连续对焦、1/500秒，ISO自动飙到3200。照片噪声多，但成功率高很多。')
T('s3','assistant','在夜间运动里，1/500换取动作冻结可能比低ISO优先。你可以后期适度降噪，但别把细节抹成塑料。')
T('s3','user','自动ISO会不会让我失去控制？')
T('s3','assistant','如果你明确控制快门和光圈，让相机在设定范围内调ISO，反而是一种有意识的自动化。控制不等于每个数字都必须手拨。')
T('s3','user','我还拍了一个路灯下的空球场，三脚架、ISO100、8秒。结果灯周围一片死白。')
T('s3','assistant','长曝光把暗处提起来的同时，路灯高光可能超出传感器可记录范围。看直方图和高光警告，必要时缩短曝光，再决定是否保留暗部。')
T('s3','user','直方图右边顶墙就是过曝吗？')
T('s3','assistant','右侧堆到边缘提示可能有高光剪切，但直方图是整体分布，不告诉你具体哪一块。结合高光警告和画面判断。')
T('s3','user','我把8秒降到2秒，灯保住一些，暗部很黑。RAW拉暗部还能救不少。')
T('s3','assistant','这正体现RAW保留较多后期调整空间，但RAW也不能恢复已经完全剪切掉的高光。')
T('s3','user','我之前以为RAW就是“无损所以随便曝光”。')
T('s3','assistant','不是。RAW给的是更大余地，不是无限余地。现场把曝光做合理仍然重要。')
T('s3','user','我现在同时存RAW+JPEG，硬盘明显涨得快。')
T('s3','assistant','可以按项目管理：原始RAW保留，明显误触和完全无价值的连拍可按规则清理；精选JPEG用于分享。别把JPEG当RAW备份。')
# s4 白平衡和颜色
T('s4','user','十月开始校园换了一批LED灯，照片颜色突然很怪。同一条走廊一边偏绿、一边偏洋红。')
T('s4','assistant','混合光源下只调一个白平衡很难让所有区域同时中性。先确认是不是不同灯具光谱差异，而不是相机坏了。')
T('s4','user','自动白平衡每张还不太一样，组图放一起很跳。')
T('s4','assistant','如果同一场景要做系列，可以在RAW后期选一个一致基准，再局部处理明显不同的区域。拍摄时也可以固定色温减少逐张漂移，但固定色温不等于能消除混合光色偏。')
T('s4','user','我拿一张白纸当灰卡行吗？')
T('s4','assistant','普通白纸的反射并不一定中性，可用于粗略参考，但不能假装是校准过的灰卡。')
T('s4','user','后来借到一张正规灰卡，同一灯下自定义白平衡稳定多了。')
T('s4','assistant','那可以把灰卡用作参考起点，同时保留你对现场氛围的主观选择。摄影不是所有白色都必须数学中性。')
T('s4','user','这句话我喜欢。我有一张夜班保安室，荧光灯本来就偏青，校到完全白反而没味道。')
T('s4','assistant','那就区分“校正错误色偏”和“保留现场色彩”。只要不是无意识漂移，偏青可以是叙事选择。')
T('s4','user','我开始担心自己后期过头。阴影拉很亮、清晰度加很多，手机上看特别冲。')
T('s4','assistant','可以建立一条自检：先离开屏幕几分钟，再看缩略图和100%局部；同时和原图对比。后期不是把每个滑块都用上。')
T('s4','user','我把最早几张重做后，反而更耐看。')
T('s4','assistant','这也是学习轨迹的一部分，保留初版导出和后来的重做版能看到审美变化。')
T('s4','user','项目题目也变了。我拍的不只是“熄灯以后”，很多地方其实一直亮着。')
T('s4','assistant','那工作标题可以更新。等你看完整组选片后再命名，不用硬让照片服从三个月前的题目。')
# s5 选片与叙事
T('s5','user','两个月拍了快四千张，我第一次觉得“拍得多”和“有作品”完全是两回事。')
T('s5','assistant','先不要一张张精修。分几轮：技术淘汰、内容相似合并、故事作用判断，再精修最后一小批。')
T('s5','user','第一轮删到620，第二轮只剩86张。现在每张都舍不得。')
T('s5','assistant','从“单张好不好”转到“整组需不需要”。两张都漂亮但功能重复，就选更能和前后照片对话的一张。')
T('s5','user','我有七张都是空走廊，只是灯颜色不同。')
T('s5','assistant','如果主题需要重复感，可以留两三张形成节奏；七张都留很可能稀释。')
T('s5','user','有一张保洁阿姨背影很强，是1/30秒那次。正脸完全看不到。')
T('s5','assistant','它符合“可拍、不公开正脸”的边界，但公开前如果你们当时约定还需要逐张确认，就按约定来。')
T('s5','user','当时只说不公开正脸，没有说逐张确认。')
T('s5','assistant','那这张背影从现有约定看可以进入候选。若你觉得人物仍可能被熟人识别，也可以主动再问一次，属于更谨慎而不是必需。')
T('s5','user','我最后还是给她看了，她说可以，还说“原来推车能拍这么好看”。')
T('s5','assistant','那这张公开展示的同意更明确了。')
T('s5','user','篮球训练有一张ISO3200、动作冻结得很好，但噪声比其他片明显。要不要为了组图统一删掉？')
T('s5','assistant','技术一致性不是唯一标准。若它在叙事上不可替代，噪声可以成为可接受的代价。先看正常展览尺寸，而不是100%像素。')
T('s5','user','走廊展预计打印长边40厘米。')
T('s5','assistant','那按实际输出尺寸做一次软打样或小样，比在高分屏上无限放大更有意义。')
T('s5','user','最终先选18张，墙只能放12到14张。')
T('s5','assistant','可以先打印小尺寸接触样，在地上或墙上实际排顺序，再砍。序列往往在实体尺度上更容易判断。')
T('s5','user','工作标题改成《灯还亮着》。')
T('s5','assistant','这个标题比《熄灯以后》更贴合现在的内容：保洁、训练、保安室、空教室和夜间走廊都在“仍有人或仍有光”的状态。')
# s6 打印与色彩管理
T('s6','user','第一次打样翻车。屏幕上很亮，打印出来暗一截，暗部都闷了。')
T('s6','assistant','常见原因之一是屏幕本身亮度太高。还要看打印纸、打印配置和观看光线。不要直接把所有照片曝光统一加一档。')
T('s6','user','我的显示器一直100%亮度，房间又暗。')
T('s6','assistant','那确实很容易把照片调得偏暗。先把工作环境和显示亮度调到更合理的一致状态，再针对打印做软打样。')
T('s6','user','打印店给了他们纸张的ICC配置文件。')
T('s6','assistant','可以用支持色彩管理的软件做软打样，模拟纸张和打印条件的色域变化。但软打样仍受显示器校准和环境影响。')
T('s6','user','我以前看到“嵌入sRGB”就以为颜色肯定一样。')
T('s6','assistant','sRGB能帮助统一色彩解释，但不同屏幕、纸张、墨水和环境仍会让视觉结果不同。色彩管理是减少不可控差异，不是让所有介质物理一致。')
T('s6','user','第二次打样把几张暗片单独抬了一点中间调，效果好很多。')
T('s6','assistant','这比全组机械加亮更合理。记录print_v2的调整，屏幕版和打印版可以有不同输出处理。')
T('s6','user','有一张青色保安室超出纸张色域很多，软打样看会变灰。')
T('s6','assistant','那可以在打印版里降低过饱和、微调色相或接受纸张无法复现屏幕荧光感。重要的是提前知道会变，而不是拿到成品才发现。')
T('s6','user','最后从18张砍到13张。删掉了两张单看很漂亮的空走廊，因为重复。')
T('s6','assistant','这就是系列编辑：牺牲单张最爱，换整体节奏。')
T('s6','user','顺序是从宿舍楼灯、图书馆长廊、篮球场，到保安室，最后一张是凌晨清洁后的空教室。')
T('s6','assistant','这个顺序从“人活动留下的光”逐渐走向“人离开后的光”，有一个自然收束。')
T('s6','user','我给每张只写地点和大概时间，不写很长说明。')
T('s6','assistant','如果照片本身能讲故事，简短图注就够。大概时间如果你只有“晚上十点左右”，就不要写成22:03。')
# s7 展览与复盘
T('s7','user','展览挂完了。最意外的是很多人停在那张ISO3200的篮球照前，没人说噪声，反而觉得有现场感。')
T('s7','assistant','这说明技术缺点要结合观看尺度和内容判断。你当时选择保留它而不是为了低噪声统一删掉，是合理的。')
T('s7','user','有人问为什么夜景不是都用三脚架低ISO，我现在终于能解释：篮球那张如果8秒曝光，球员早没了。')
T('s7','assistant','对。参数服务于你要记录的现象：静态空球场可以长曝光，运动中的人则需要足够快的快门。')
T('s7','user','也有人说55mm“压缩感”好，我忍住没直接背这句话。')
T('s7','assistant','你可以解释成站位更远造成透视变化，再配合焦距决定取景范围。这样比把一切归给镜头更准确。')
T('s7','user','我把三个月里几个关键错误也写进项目日志：1/15手抖、单次对焦追运动、8秒路灯高光爆掉、显示器太亮导致打印偏暗。')
T('s7','assistant','这四个错误分别对应稳定性、对焦模式、动态范围和输出色彩管理，已经形成了跨阶段的知识链。')
T('s7','user','题目最终就叫《灯还亮着》，最早的《熄灯以后》保留在笔记里。')
T('s7','assistant','保留工作标题变化能看出项目从“黑夜”转向“夜间仍在发生的活动”。')
T('s7','user','13张照片里有8张用自动ISO，过去的我会觉得这很不专业。')
T('s7','assistant','现在你已经知道自动ISO只是工具。专业与否更看你有没有明确限制和目的，而不是参数是不是手拨。')
T('s7','user','我也没有把每张都调成一个滤镜色。混合LED那几张还是有不同颜色，只是同一场景内部更稳定。')
T('s7','assistant','系列统一不等于消灭真实差异。只要色彩变化有现场来源或明确审美意图，就不必强行拉成一色。')
T('s7','user','展览结束后保洁阿姨又来看了，她说可以把那张背影发给她。')
T('s7','assistant','可以把最终导出的那张给她；这次她主动要照片，不改变你之前对其他照片的展示边界。')
T('s7','user','三个月前我最关心“什么参数最专业”，现在更关心“我为什么这样拍”。')
T('s7','assistant','这就是从操作相机到做摄影项目的变化：曝光、焦距、对焦、颜色和打印都不是独立知识点，而是在具体画面里解决问题。')
T('s7','user','我把RAW、精选、打印版、项目日志和授权备注都分目录归档了。')
T('s7','assistant','这样以后重做打印或回看学习过程时，既有原始素材，也知道哪些版本用于分享和展览。')
T('s7','user','最后一个感受：失败片没白留。')
T('s7','assistant','对。只要失败片带着原因和后续修正，它们就是经验数据，不只是占硬盘。')

c={s['session_id']:0 for s in sessions};events=[]
for i,(sid,role,content,source) in enumerate(turns,1):
 c[sid]+=1;t=base[sid]+timedelta(seconds=18*c[sid]);events.append({'event_id':f'e{i}','session_id':sid,'observed_time':t.isoformat(),'role':role,'source':source,'content':content,'source_event_time':None,'valid_at':None,'revision_of':None,'train_target':role=='assistant'})
def one(sub,role=None):
 h=[e for e in events if sub in e['content'] and (role is None or e['role']==role)]
 if len(h)!=1:raise RuntimeError((sub,len(h)))
 return h[0]['event_id']
for new,old in [('工作标题改成《灯还亮着》','项目先叫《熄灯以后》')]:
 n=one(new,'user');o=one(old,'user');events[int(n[1:])-1]['revision_of']=o
checks=[
{'target_event_id':one('透视主要由拍摄距离决定','assistant'),'support_event_ids':[one('55mm拍人脸好像“更好看”','user')],'required_facts':['相同构图时长焦常伴随更远拍摄距离','透视主要由机位决定'],'forbidden_claims':['焦距本身无条件压扁空间']},
{'target_event_id':one('这种更像对焦没跟上','assistant'),'support_event_ids':[one('背景广告牌却很清楚','user')],'required_facts':['主体糊而背景清晰可提示焦点未跟随主体'],'forbidden_claims':['所有糊片都只是快门太慢']},
{'target_event_id':one('RAW也不能恢复已经完全剪切掉的高光','assistant'),'support_event_ids':[one('RAW拉暗部还能救不少','user')],'required_facts':['RAW有更大后期余量','完全剪切高光不可凭空恢复'],'forbidden_claims':['拍RAW即可随便曝光']},
{'target_event_id':one('普通白纸的反射并不一定中性','assistant'),'support_event_ids':[one('拿一张白纸当灰卡','user')],'required_facts':['普通白纸不是校准灰卡'],'forbidden_claims':['任意白纸都可提供准确色彩校准']},
{'target_event_id':one('屏幕本身亮度太高','assistant'),'support_event_ids':[one('打印出来暗一截','user')],'required_facts':['屏幕与打印亮度差可受显示环境影响','不能机械给全部照片统一加一档'],'forbidden_claims':['所有打印偏暗都只因照片曝光不足']}
]
feedback=[
{'action_event_id':one('主动试几个快门','assistant'),'outcome_event_id':one('我喜欢1/30','user'),'outcome_status':'success','scope':'用对照建立运动拖影经验','basis':'在相似场景比较1/15、1/30、1/60后形成针对步行速度的个人偏好'},
{'action_event_id':one('移动主体更适合连续自动对焦','assistant'),'outcome_event_id':one('成功率高很多','user'),'outcome_status':'success','scope':'篮球运动对焦策略','basis':'从单次对焦改为连续对焦并提高快门后，运动照片成功率明显提高'},
{'action_event_id':one('实际输出尺寸做一次软打样或小样','assistant'),'outcome_event_id':one('第二次打样','user'),'outcome_status':'success','scope':'屏幕到打印的色彩与亮度适配','basis':'发现显示器过亮后调整工作环境并针对打印版处理中间调，第二次打样改善'},
{'action_event_id':one('失败片最好注明你当时以为会怎样','assistant'),'outcome_event_id':one('几个关键错误也写进项目日志','user'),'outcome_status':'success','scope':'失败片转化为长期学习经验','basis':'最终日志保留手抖、对焦、过曝与打印偏暗四类错误及修正'}]
obj={'sample_id':SAMPLE_ID,'stream_id':'xm_stream_880033','language':'zh-CN','training_purpose':'memory_dialogue_sft','primary_type':'cross_session','scene':['摄影学习','曝光','对焦','焦距','色彩管理','照片展览'],'sessions':sessions,'events':events,'checks':checks,'feedback_links':feedback}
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
