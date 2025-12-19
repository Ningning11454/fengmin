import streamlit as st
import pickle
import pandas as pd

# 设置页面配置：标题、图标、宽布局
st.set_page_config(
    page_title="企鹅分类器",
    page_icon=":penguin:",
    layout='wide'
)

# 侧边栏：页面选择器
with st.sidebar:
    st.image('images/rigth_logo.png', width=100)  # 侧边栏logo（需提前准备图片文件）
    st.title('请选择页面')
    page = st.selectbox(
        "请选择页面",
        ["简介页面", "预测分类页面"],
        label_visibility='collapsed'  # 隐藏选择框默认标签
    )

# ---------------------- 简介页面 ----------------------
if page == "简介页面":
    st.title("企鹅分类器:penguin:")
    
    # 数据集介绍
    st.header('数据集介绍')
    st.markdown("""
    帕尔默群岛企鹅数据集是用于数据探索和数据可视化的一个出色的数据集，也可以作为机器学习入门练习。
    该数据集是由 Gorman 等收集，并发布在一个名为 palmerpenguins 的R语言包，以对南极企鹅种类进行分类和研究。
    该数据集记录了344 行观测数据，包含3个不同物种的企鹅：阿德利企鹅、巴布亚企鹅和帽带企鹅的各种信息。
    """)
    
    # 三种企鹅卡通图像展示
    st.header('三种企鹅的卡通图像')
    st.image('images/penguins.png', width=800)  # 需提前准备企鹅合集图片

# ---------------------- 预测分类页面 ----------------------
elif page == "预测分类页面":
    st.header("预测企鹅分类")
    st.markdown("""
    这个 web应用是基于帕尔默群岛企鹅数据集构建的模型。
    只需输入6个信息，就可以预测企鹅的物种，使用下面的表单开始预测吧！
    """)
    
    # 页面布局：3列（表单列+间隔列+图片列）
    col_form, col_spacer, col_logo = st.columns((3, 1, 2))
    
    with col_form:
        # 创建用户输入表单
        with st.form('user_inputs'):
            # 1. 栖息岛屿选择
            island = st.selectbox('企鹅栖息的岛屿', options=('托尔森岛', '比斯科群岛', '德里姆岛'))
            
            # 2. 性别选择
            sex = st.selectbox('性别', options=['雄性', '雌性'])
            
            # 3. 数值特征输入（带最小值限制）
            bill_length = st.number_input('喙的长度(毫米)', min_value=0.0)
            bill_depth = st.number_input('喙的深度(毫米)', min_value=0.0)
            flipper_length = st.number_input('翅膀的长度(毫米)', min_value=0.0)
            body_mass = st.number_input('身体质量(克)', min_value=0.0)
            
            # 预测提交按钮
            submitted = st.form_submit_button('预测分类')
    
    # 初始化岛屿编码变量
    island_biscoe, island_dream, island_torgerson = 0, 0, 0
    # 根据选择的岛屿进行编码
    if island == '比斯科群岛':
        island_biscoe = 1
    elif island == '德里姆岛':
        island_dream = 1
    elif island == '托尔森岛':
        island_torgerson = 1
    
    # 初始化性别编码变量
    sex_male, sex_female = 0, 0
    # 根据选择的性别进行编码
    if sex == '雌性':
        sex_female = 1
    elif sex == '雄性':
        sex_male = 1
    
    # 构建模型输入数据（与训练时特征顺序一致）
    format_data = [
        bill_length, bill_depth, flipper_length, body_mass,
        island_dream, island_torgerson, island_biscoe,
        sex_male, sex_female
    ]
    
    # 加载预训练模型和类别映射文件
    try:
        # 加载随机森林模型
        with open('rfc_model.pkl', 'rb') as f:
            rfc_model = pickle.load(f)
        
        # 加载类别映射（编码→物种名称）
        with open('output_uniques.pkl', 'rb') as f:
            output_uniques_map = pickle.load(f)
    except FileNotFoundError:
        st.error("模型文件或映射文件未找到！请确保 rfc_model.pkl 和 output_uniques.pkl 存在于当前目录。")
        st.stop()
    
    # 预测逻辑执行（表单提交后）
    predict_result_species = None
    if submitted:
        # 验证所有数值输入不为空
        if all([bill_length > 0, bill_depth > 0, flipper_length > 0, body_mass > 0]):
            # 构造与训练数据格式一致的数据框（避免特征名不匹配警告）
            format_data_df = pd.DataFrame(
                data=[format_data],
                columns=rfc_model.feature_names_in_
            )
            
            # 模型预测（返回类别编码）
            predict_result_code = rfc_model.predict(format_data_df)[0]
            
            # 编码映射为物种名称
            predict_result_species = output_uniques_map[predict_result_code][0]
            
            # 显示预测结果
            st.success(f'根据您输入的数据，预测该企鹅的物种名称是：**{predict_result_species}**')
        else:
            st.warning("请填写所有数值输入项（均需大于0）！")
    
    # 图片列显示逻辑
    with col_logo:
        if not submitted:
            # 未提交时显示默认logo
            st.image('images/rigth_logo.png', width=300)
        else:
            if predict_result_species:
                # 预测后显示对应物种图片（需提前准备对应命名的图片文件）
                st.image(f'images/{predict_result_species}.png', width=300)
            else:
                st.image('images/rigth_logo.png', width=300)
