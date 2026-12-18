from __future__ import annotations

"""
Static curated travel knowledge base for Hybrid RAG.

Architectural boundary:
- Static / low-frequency rules (refund policies, member benefits, coupon rules, destination guides)
  live in RAG with structured metadata and document version control.
- Real-time / transactional data (flight availability, live prices, hotel inventory, user orders)
  NEVER goes into RAG; it is fetched live via standardized MCP Tools.
"""

KNOWLEDGE_VERSION = "kb-2026.10-v2"

TRAVEL_DOCUMENTS: list[dict] = [
    {
        "doc_id": "POL-FLIGHT-01",
        "title": "国内机票退改签规则（普通经济舱与全价舱）",
        "category": "refund_policy",
        "version": KNOWLEDGE_VERSION,
        "section": "3.1 机票退票手续费标准",
        "content": (
            "国内机票退票费率按起飞前时间阶梯计算：起飞前7天(含)以上退票收取票面价5%手续费；"
            "起飞前48小时至7天收取10%；起飞前4小时至48小时收取20%；起飞前4小时以内及起飞后收取40%。"
            "全价Y舱与白金会员专享票在起飞前4小时以上免收首次改签费。机场建设费与燃油附加费在退票时全额退还。"
        ),
    },
    {
        "doc_id": "POL-FLIGHT-02",
        "title": "航班延误与航变非自愿退改政策",
        "category": "refund_policy",
        "version": KNOWLEDGE_VERSION,
        "section": "3.2 航变免费退改",
        "content": (
            "因航司原因导致航班取消、起飞时间提前超过15分钟或延误超过2小时，乘客可申请非自愿全额退票或免费改签至前后3天内同航司航班，"
            "免收退改手续费。系统会自动核验航变通知单，高危退票执行前仍需用户二次确认。"
        ),
    },
    {
        "doc_id": "POL-HOTEL-01",
        "title": "酒店订单取消与担保扣款说明",
        "category": "refund_policy",
        "version": KNOWLEDGE_VERSION,
        "section": "4.1 免费取消时限",
        "content": (
            "支持免费取消的酒店订单，在入住日当天18:00前可免费取消并全额原路退回；"
            "超过18:00取消将扣除首晚房费作为违约金。不可取消特惠房型下单确认后不支持免费退改，请下单前核对房型政策标签。"
        ),
    },
    {
        "doc_id": "POL-MEMBER-01",
        "title": "生态会员权益与贵宾礼遇手册",
        "category": "member_policy",
        "version": KNOWLEDGE_VERSION,
        "section": "2.1 金卡与白金会员权益",
        "content": (
            "黄金会员每年享2次国内机场贵宾厅权益及酒店延迟退房至14:00；"
            "白金会员每年享6次贵宾厅、酒店免费双早、延迟退房至16:00，以及每月1张满800减100机票立减券。"
            "会员权益绑定本人实名账户，不可转赠他人使用。"
        ),
    },
    {
        "doc_id": "POL-COUPON-01",
        "title": "出行优惠券叠加与退券规则",
        "category": "coupon_policy",
        "version": KNOWLEDGE_VERSION,
        "section": "5.1 优惠券使用门槛",
        "content": (
            "单笔订单仅支持使用1张满减优惠券，不可与企业协议价叠加。机票立减券仅限票面价满足门槛时抵扣（不含机建燃油税）。"
            "订单在优惠券有效期内全额取消退款后，优惠券将在15分钟内原路退回账户；若已过有效期则不予补发。"
        ),
    },
    {
        "doc_id": "POL-INVOICE-01",
        "title": "企业商旅报销与电子行程单开具指南",
        "category": "invoice_policy",
        "version": KNOWLEDGE_VERSION,
        "section": "6.1 报销凭证获取",
        "content": (
            "机票行程完成后可在订单详情申请航空运输电子客票行程单（数电票），通常10分钟内推送至预留邮箱；"
            "酒店住宿增值税专用发票支持离店后30天内在线申请，需填写准确的纳税人识别号与企业抬头。"
        ),
    },
    {
        "doc_id": "GUIDE-SANYA-01",
        "title": "三亚3天2晚亲子与度假目的地攻略",
        "category": "destination_guide",
        "version": KNOWLEDGE_VERSION,
        "section": "热门目的地 · 三亚",
        "content": (
            "三亚最佳旅游季节为11月至次年4月。海棠湾适合高端亲子度假酒店（近免税城、私密沙滩），"
            "亚龙湾海水清澈适合浮潜与家庭游，大东海与三亚湾交通便利且性价比高。建议安排：Day1 抵达入住亚龙湾/海棠湾看日落，"
            "Day2 蜈支洲岛或热带天堂森林公园，Day3 免税城购物与椰梦长廊返程。"
        ),
    },
    {
        "doc_id": "GUIDE-SHANGHAI-01",
        "title": "上海商旅出差与周末2日行程攻略",
        "category": "destination_guide",
        "version": KNOWLEDGE_VERSION,
        "section": "热门目的地 · 上海",
        "content": (
            "上海商旅优先选择虹桥枢纽或陆家嘴/张江地铁沿线酒店，兼顾高铁与机场通勤。"
            "虹桥机场/火车站乘地铁2号线直达静安寺、南京东路与陆家嘴。2日休闲推荐：Day1 外滩、豫园、陆家嘴夜景，"
            "Day2 武康路、安福路CityWalk与徐家汇书院。"
        ),
    },
    {
        "doc_id": "GUIDE-CHENGDU-01",
        "title": "成都3天美食与熊猫基地游玩攻略",
        "category": "destination_guide",
        "version": KNOWLEDGE_VERSION,
        "section": "热门目的地 · 成都",
        "content": (
            "成都适合四季出行，建议住在春熙路/太古里或地铁1/3号线沿线。大熊猫繁育研究基地建议早上8点前入园看花花与早间活动，"
            "下午逛宽窄巷子、人民公园喝盖碗茶，晚上在玉林路或建设路体验地道川菜与火锅。双流机场距市区近，天府机场可乘地铁18号线快线直达。"
        ),
    },
]
