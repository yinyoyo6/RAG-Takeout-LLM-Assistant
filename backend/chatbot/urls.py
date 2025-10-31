"""
Chatbot URL Configuration
定义所有API路由
"""
from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),  # API根路径
    path('chat', views.chat, name='chat'),  # 对话接口
    path('classify', views.classify, name='classify'),  # 分类测试
    path('health', views.health, name='health'),  # 健康检查
    path('reset', views.reset, name='reset'),  # 重置会话
]

