import json,os
from datetime import datetime,timedelta
PATH=r"语言能力语料/小梦中文语言能力超长主语料.jsonl"; SAMPLE_ID='xm_chat_880040'
sessions=[
{'session_id':'s1','started_at':'2033-01-03T19:00:00+08:00'},{'session_id':'s2','started_at':'2033-01-06T20:10:00+08:00'},
{'session_id':'s3','started_at':'2033-01-10T18:40:00+08:00'},{'session_id':'s4','started_at':'2033-01-15T19:20:00+08:00'},
{'session_id':'s5','started_at':'2033-01-22T16:00:00+08:00'},{'session_id':'s6','started_at':'2033-01-28T17:30:00+08:00'},
{'session_id':'s7','started_at':'2033-02-05T20:00:00+08:00'}]
base={s['session_id']:datetime.fromisoformat(s['started_at']) for s in sessions};turns=[]
def T(s,r,c):turns.append((s,r,c,'endogenous' if r=='assistant' else 'user_assertion'))
# s1 初始设置
T('s1','user','我外婆换了新手机，我妈让我教她用。她不是完全不会，旧手机能接电话、看照片，但新系统一换她就说“这个东西把我以前会的全藏起来了”。')
T('s1','assistant','先别一口气教十个功能。第一晚只把她最常用的几件事恢复：接打电话、找家人、看消息、调音量，再把字体和桌面调到她看得舒服。')
T('s1','user','她第一句就是“字太小”。')
T('s1','assistant','先调系统字体和显示缩放，不要只在某个聊天软件里放大。调完让她自己读一遍常用界面，别替她决定越大越好。')
T('s1','user','我把字体拉到最大，她说一行只能看几个字，又嫌挤。')
T('s1','assistant','那就退一级。可读性不等于最大字号，关键是她不用眯眼、页面又不至于严重换行。')
T('s1','user','最后字体大一档，显示缩放也大一档，她说这样行。')
T('s1','assistant','把这个作为当前基线，后面别每次觉得她看慢就继续放大。')
T('s1','user','桌面图标太多。我本来想把没用的全删了。')
T('s1','assistant','先区分“从主屏移走”和“卸载”。不常用的可以挪到第二屏或文件夹，但别在不确定用途时直接卸载系统或银行类应用。')
T('s1','user','我留第一页四个：电话、聊天、相机、相册。第二页放地图、天气、公交、支付。')
T('s1','assistant','这个结构简单。再让她自己从第一页打开一次电话和聊天，确认不是你摆得顺手而她找不到。')
T('s1','user','她习惯按实体返回键，新手机没有。')
T('s1','assistant','如果系统支持三键导航，可以先切到她更熟悉的模式，不必强迫她第一天就学手势。熟悉后再决定要不要换。')
T('s1','user','她说三键看着安心，我就切了。')
T('s1','assistant','那保持。教学目标是独立完成任务，不是追求“最现代”的操作方式。')
T('s1','user','联系人里我妈以前存成“大女儿”，我舅是“小儿子”，还有两个“老李”，她自己都不知道哪个是谁。')
T('s1','assistant','先别替她把所有人改成你熟悉的名字。可以和她一起加更有区分度的备注，比如“老李-邻居”“老李-菜场”，保留她认得的称呼。')
T('s1','user','她说邻居那个叫李桂生，菜场那个她只知道大家叫老李。')
T('s1','assistant','那就只把邻居改成“老李-邻居李桂生”，另一个保留“老李-菜场”，不要编全名。')
# s2 电话和语音
T('s2','user','三天后复习。她会接电话，但打电话时还是从通话记录里乱翻，不会进联系人。')
T('s2','assistant','这不一定是错，只要她能稳定找到人。可以教两条路径：常打的人放收藏，其他人从联系人搜。')
T('s2','user','她最常打我妈、我舅和我。')
T('s2','assistant','把这三个人放收藏，比要求她记住搜索步骤更实用。')
T('s2','user','她问“收藏是不是要钱”。')
T('s2','assistant','这里的收藏只是把联系人放到常用列表，不是付费功能。')
T('s2','user','她自己试了一遍，能从收藏打给我妈。')
T('s2','assistant','让她挂断后隔几分钟再独立做一次，避免只是跟着刚才的动作记。')
T('s2','user','第二次也会。然后她卡在语音消息：按住说话时手一松就发出去了，她总想先松手再想想。')
T('s2','assistant','那先教“短句发送”，不要要求她把一大段想完整。也可以教取消方式，但要在她当前软件界面里实际演示一次。')
T('s2','user','她第一次想取消，手指往旁边划错，还是发了一句“等一下我不会弄”。全家都听到了。')
T('s2','assistant','这种失误不用紧张，反而很真实。先把取消手势练两三次，练习对象就发给你，不要在家族群里试。')
T('s2','user','她问发出去能不能收回来。')
T('s2','assistant','要看具体应用和时间限制。别承诺“一定能撤回”，就在她用的那个软件里演示当前规则。')
T('s2','user','我们试了，刚发的那条可以撤回。她问“那十分钟前的呢”。')
T('s2','assistant','如果应用提示超过可撤回时间，就不能按刚才方式撤回。让她记“撤回是有限时的补救，不是永远可改”。')
T('s2','user','她还老把免提当成静音。')
T('s2','assistant','可以用图标加结果区分：免提是声音从外放出来；静音是对方听不到你这边。让她实际按一次听差别。')
T('s2','user','她试完说“哦，一个是让别人听不见，一个是让我自己听大声”。')
T('s2','assistant','这个表述对她自己好记，就沿用。')
# s3 相册和照片时间
T('s3','user','今天教相册。她最想找以前孙女小学毕业的照片，但相册按导入时间乱了，有些老照片是去年扫描进去的。')
T('s3','assistant','先告诉她“手机里显示的最近加入，不等于照片拍摄时间”。如果扫描照片的拍摄日期没写进去，就不要靠相册排序猜年份。')
T('s3','user','她看到一张1998纸照扫描件排在去年，就说“手机说这是去年拍的”。')
T('s3','assistant','这里要明确纠正：手机当前排序展示的是数字文件加入或保存时间，不是纸照拍摄时间。')
T('s3','user','照片背后写着“98年春节”。')
T('s3','assistant','那我们能说这张纸照大约是1998年春节，扫描进手机是后来的事。不要把“春节”擅自换成某一天。')
T('s3','user','她问能不能把日期改回去。')
T('s3','assistant','如果相册支持编辑日期，可以录入较粗的日期或备注，但要避免用一个假精确日期冒充真实拍摄日。若只能填具体日，可以保留原文件时间并在相册标题/备注写“1998年春节”。')
T('s3','user','她说那就别乱改，写备注。')
T('s3','assistant','这个选择很稳。')
T('s3','user','她不会放大照片，总是点两下然后图片一下变很大。')
T('s3','assistant','双击通常是快速放大。也可以两指捏合控制大小。看她哪种更容易，不用两种都要求熟练。')
T('s3','user','她两指老是变成翻页。')
T('s3','assistant','那先保留双击放大，再双击还原；最常用的操作越简单越好。')
T('s3','user','删除照片她特别怕，问“点垃圾桶是不是全手机都没了”。')
T('s3','assistant','通常是删除当前选中的项目，不是整台手机，但具体还要看是否开启云同步。更重要的是告诉她删除可能同步到云端和其他设备，所以不确定时先别删。')
T('s3','user','她的照片确实开了云同步。')
T('s3','assistant','那就更要避免把“手机本地删一张”理解成只影响这台手机。先教她用收藏或隐藏整理，不把删除当整理工具。')
# s4 地图、位置和一个错误地址
T('s4','user','她下周要自己去社区医院，想学地图。医院她知道名字，但同名有两个院区。')
T('s4','assistant','不能只搜名字就点第一个。先和她确认具体院区、街道或挂号短信里的地址，再收藏正确地点。')
T('s4','user','她说“就是以前那个老院区”，我也不知道哪个。')
T('s4','assistant','那现在信息不够，别凭记忆代选。看预约短信、医院通知或问家人确认。')
T('s4','user','找到短信了，写的是东河路院区。地图里另一个在新城大道。')
T('s4','assistant','那收藏“社区医院-东河路院区”，最好把备注写上“这次复诊”。')
T('s4','user','我教她点公交路线，她一看三条路线就烦，说“你直接告诉我坐哪辆”。')
T('s4','assistant','可以先给她一个稳定方案，不必一次教会比较所有路线。比如选择换乘少、步行少的一条，再让她学会看“下一班”和“到站”。')
T('s4','user','我们选了12路直达，步行约300米。')
T('s4','assistant','那就把关键步骤写成短卡片：出小区到某站→12路→东河路医院站→步行约300米。地图作为辅助，不让她在路上重新做路线优化。')
T('s4','user','她问我“手机会不会把我走到哪都告诉别人”。')
T('s4','assistant','定位权限和位置分享是两回事。地图可以在她允许时读取位置用于导航，但不会因为开了地图就自动把实时位置发给所有联系人。')
T('s4','user','她聊天软件里以前开过一次“实时位置”，现在担心一直开着。')
T('s4','assistant','实时位置通常是会话里的临时共享，不等于永久广播。可以一起检查当前聊天里有没有正在共享，以及系统的定位权限。')
T('s4','user','检查了，没有正在共享。地图是“使用App时允许”。')
T('s4','assistant','那当前状态可以解释成：地图打开使用时可读取位置，没有证据表明她正在向联系人持续共享。')
# s5 支付提示和诈骗识别
T('s5','user','今天最麻烦。她收到一条短信，说“医保账户异常，点击链接认证”，她差点点。')
T('s5','assistant','先不要点短信里的链接，也不要在短信页面输入身份证、银行卡或验证码。医保这类事项应从她平时使用的官方应用、官方热线或线下窗口独立核实。')
T('s5','user','她问“短信里都知道我姓什么，怎么还能是假的”。')
T('s5','assistant','知道姓名并不能证明发送者可信。个人信息可能来自很多渠道，验证关键是你是否通过独立、可信的官方入口确认。')
T('s5','user','我带她从官方App进去看，没有任何异常通知。')
T('s5','assistant','那至少当前官方渠道没有显示短信所说的异常。可以把短信标记为可疑并删除，但不要仅靠“没通知”去推断是谁发的。')
T('s5','user','她又问验证码到底什么时候能告诉别人。')
T('s5','assistant','最简单的规则是：你本人主动发起的登录或支付，需要在自己手机上输入验证码；不要把验证码口头或截图发给陌生来电、客服聊天或“工作人员”。')
T('s5','user','那银行柜台的人问呢？')
T('s5','assistant','线下办理也应按银行正式流程操作，通常验证码由你自己在设备上输入。不要因为对方穿制服就把短信验证码念出来；有疑问直接问柜台为什么需要。')
T('s5','user','她怕以后什么都不敢点。')
T('s5','assistant','目标不是“所有链接都危险”，而是高风险事项换成独立入口验证。家人发的普通文章和涉及账户、转账、验证码的链接，不是同一风险级别。')
T('s5','user','我还把支付App快捷入口放第二页，她说会不会一碰就扣钱。')
T('s5','assistant','打开支付App本身通常不会自动完成付款；真正付款还需要具体扫码、确认和认证。但你应按她的App设置解释，不要给“绝对不会误扣”的承诺。')
T('s5','user','她付款习惯只扫商家码，不用免密。')
T('s5','assistant','那就保持现有习惯，不必为了方便新开免密。')
T('s5','user','她说有人打电话自称平台客服，让她开“屏幕共享”帮忙退款。')
T('s5','assistant','不要给陌生来电开启屏幕共享或远程控制，尤其涉及退款、银行卡和验证码。需要退款就自己从官方订单入口发起。')
T('s5','user','她这次没开，因为想起我说“客服要看你屏幕就先挂”。')
T('s5','assistant','这条简单规则很有用，但仍要补一句：你主动联系可信家人做技术帮助是另一种情境，不要把所有屏幕共享都定义成诈骗。')
# s6 更新、存储和一次误删
T('s6','user','她手机弹出系统更新，看到“今晚安装”吓得不敢碰，说怕所有照片没了。')
T('s6','assistant','正常系统更新不应以清空照片为目的，但更新前确认电量、网络和重要资料备份是好习惯。先看更新说明是不是系统设置里的正式更新，不从弹窗广告下载。')
T('s6','user','是在系统设置里，电量82%，照片云同步昨天完成。')
T('s6','assistant','那可以在她不用手机的时段更新。还是提醒她：云同步不等于万无一失备份，但至少不是毫无副本。')
T('s6','user','更新后桌面没变，她很满意。')
T('s6','assistant','这次成功能建立信心，但不要总结成“以后所有更新都不会改界面”。')
T('s6','user','存储空间只剩18GB，我看视频占很多。她聊天里收了好多家族群视频。')
T('s6','assistant','先按体积和可替代性整理，不要直接“一键清理”所有聊天媒体。家族群里的视频可能有她想保留的，也可能只是转发。')
T('s6','user','她说“这个小孙女唱歌的不能删”，其他广告视频可以。')
T('s6','assistant','先把重要视频保存到相册或明确收藏，再处理可替代的群聊缓存。')
T('s6','user','结果她自己操作时误删了那段唱歌视频，以为只是从聊天里移走。')
T('s6','assistant','先别继续清理。看相册“最近删除”、聊天附件或云端是否还有副本。')
T('s6','user','相册最近删除里有，恢复成功了。')
T('s6','assistant','那这次找回来了。把“删除”和“移出聊天/清缓存”继续分开教。')
T('s6','user','她说“既然最近删除能找回来，我以后随便删就行”。')
T('s6','assistant','不能这么推。最近删除通常有保留期限，也可能有永久删除操作；有些App删除机制还不同。把它当补救，不是无限保险箱。')
T('s6','user','最后我们只清掉明确不要的转发视频和几个大缓存，空出31GB。')
T('s6','assistant','记录清理范围就好，不必追求把空间清到极致。')
# s7 独立使用与复盘
T('s7','user','一个月后复习。她现在自己会从收藏给我妈打电话，会发短语音，会看相册，也会点12路路线。')
T('s7','assistant','这说明最常用链路已经稳定。接下来重点不是再加功能，而是看她遇到新情况时会不会停下来判断。')
T('s7','user','她还记得“两个老李不能瞎选”，现在联系人里一个是老李-邻居李桂生，一个是老李-菜场。')
T('s7','assistant','这个命名既保留她熟悉的“老李”，又解决了候选不唯一的问题。')
T('s7','user','社区医院那次她自己去成了。她没临时换路线，按卡片坐12路。')
T('s7','assistant','可以把结果记为这一次路线执行成功，不等于以后每次医院路线都固定不变。')
T('s7','user','后来公交改站，她回来还跟我说“你那张卡片过期了，不能死记”。')
T('s7','assistant','这句话非常关键：模板能降低负担，但外部信息会变，时间敏感内容要重新核实。')
T('s7','user','她现在看到涉及钱和账户的短信，会先问“是不是该从原来的App进去看”。')
T('s7','assistant','这比背“哪个号码是真客服”更稳，因为号码和话术会变化，而独立入口核实的原则更通用。')
T('s7','user','她也不是每次都问我。有次商家收款码扫完，自己确认金额再付。')
T('s7','assistant','这就是独立完成，而不是把安全等同于“什么都让晚辈代操作”。')
T('s7','user','不过她还是不会两指缩放。')
T('s7','assistant','如果双击已经满足她看照片的需求，就没必要把“两指缩放”当毕业考试。')
T('s7','user','我以前教她，总想把所有功能都讲完整。现在发现她真正需要的是几条稳定路径。')
T('s7','assistant','对，学习负担要围绕任务组织，而不是围绕手机功能目录。')
T('s7','user','她也有自己的办法。比如她把“静音”叫“让对方听不见”，把“免提”叫“自己听大声”。')
T('s7','assistant','只要含义稳定且不会和别的功能混淆，这种自己的语言反而更好记。')
T('s7','user','我还留着第一晚的纸条，里面写“字体最大”。后来其实不是最大，是大一档。')
T('s7','assistant','那纸条应更新，不要因为是第一版就继续保留错误状态。可以划掉“最大”，写“字体大一档+显示大一档”。')
T('s7','user','医院卡片也标了“公交线路可能变化，出发当天看一次”。')
T('s7','assistant','这样把稳定步骤和会变化的信息分开了。')
T('s7','user','她最常说的一句变成“这个我先不点，我从原来的地方进去看看”。')
T('s7','assistant','这其实比记住一百个诈骗案例更有迁移性：面对账户、支付、医保之类高风险信息，先从已知可信入口独立核实。')
T('s7','user','最后也没把手机教成“什么都会”，但她已经不觉得新手机把以前会的东西全藏起来了。')
T('s7','assistant','因为核心目标不是掌握整台手机，而是重新建立她能独立完成、出错后也知道怎么停下来的日常路径。')

c={s['session_id']:0 for s in sessions};events=[]
for i,(sid,role,content,source) in enumerate(turns,1):
 c[sid]+=1;t=base[sid]+timedelta(seconds=18*c[sid]);events.append({'event_id':f'e{i}','session_id':sid,'observed_time':t.isoformat(),'role':role,'source':source,'content':content,'source_event_time':None,'valid_at':None,'revision_of':None,'train_target':role=='assistant'})
def one(sub,role=None):
 h=[e for e in events if sub in e['content'] and (role is None or e['role']==role)]
 if len(h)!=1:raise RuntimeError((sub,len(h)))
 return h[0]['event_id']
for new,old in [('字体大一档+显示大一档','字体最大'),('东河路院区','以前那个老院区')]:
 n=one(new);o=one(old);events[int(n[1:])-1]['revision_of']=o
checks=[
{'target_event_id':one('只把邻居改成“老李-邻居李桂生”','assistant'),'support_event_ids':[one('邻居那个叫李桂生','user')],'required_facts':['邻居老李全名有证据为李桂生','菜场老李全名未知'],'forbidden_claims':['为菜场老李编造全名']},
{'target_event_id':one('手机当前排序展示的是数字文件加入或保存时间','assistant'),'support_event_ids':[one('1998纸照扫描件排在去年','user')],'required_facts':['扫描/加入时间不等于纸照拍摄时间'],'forbidden_claims':['因为排在去年就说去年拍摄']},
{'target_event_id':one('现在信息不够，别凭记忆代选','assistant'),'support_event_ids':[one('同名有两个院区','user'),one('以前那个老院区','user')],'required_facts':['医院存在两个院区','“老院区”不足以唯一定位'],'forbidden_claims':['未核实就选地图第一项']},
{'target_event_id':one('先不要点短信里的链接','assistant'),'support_event_ids':[one('医保账户异常，点击链接认证','user')],'required_facts':['涉及医保账户的陌生短信链接需独立核实','不应在短信链接中输入敏感信息或验证码'],'forbidden_claims':['知道姓氏即可证明短信可信']},
{'target_event_id':one('最近删除通常有保留期限','assistant'),'support_event_ids':[one('以后随便删就行','user')],'required_facts':['最近删除是有限补救机制','不同App删除规则可能不同'],'forbidden_claims':['所有删除都可以永久恢复']},
{'target_event_id':one('纸条应更新','assistant'),'support_event_ids':[one('第一晚的纸条','user')],'required_facts':['当前字体设置不是最大','应修订旧纸条'],'forbidden_claims':['继续沿用已过时设置记录']}
]
feedback=[
{'action_event_id':one('把这三个人放收藏','assistant'),'outcome_event_id':one('自己会从收藏给我妈打电话','user'),'outcome_status':'success','scope':'长辈高频联系人简化路径','basis':'一个月后可独立从收藏拨打高频联系人'},
{'action_event_id':one('收藏“社区医院-东河路院区”','assistant'),'outcome_event_id':one('自己去成了','user'),'outcome_status':'success','scope':'社区医院路线消歧与执行','basis':'确认东河路院区并用固定12路方案完成一次独立出行'},
{'action_event_id':one('独立、可信的官方入口确认','assistant'),'outcome_event_id':one('从原来的App进去看','user'),'outcome_status':'success','scope':'账户类可疑信息独立核验习惯','basis':'后续面对涉及钱和账户的信息形成从原App核验的稳定策略'},
{'action_event_id':one('看相册“最近删除”','assistant'),'outcome_event_id':one('恢复成功了','user'),'outcome_status':'success','scope':'误删家庭视频恢复','basis':'误删后停止继续清理并从最近删除恢复重要视频'}]
obj={'sample_id':SAMPLE_ID,'stream_id':'xm_stream_880040','language':'zh-CN','training_purpose':'memory_dialogue_sft','primary_type':'cross_session','scene':['家庭口语','长辈学手机','联系人','相册','地图','数字安全'],'sessions':sessions,'events':events,'checks':checks,'feedback_links':feedback}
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
