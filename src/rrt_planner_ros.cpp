#include <rrt_planner/rrt_planner_ros.h>
#include <pluginlib/class_list_macros.h>

// register this planner as a BaseGlobalPlanner plugin
PLUGINLIB_EXPORT_CLASS(rrt_planner::RRTPlannerROS, nav_core::BaseGlobalPlanner)

namespace rrt_planner {

    RRTPlannerROS::RRTPlannerROS(): 
        costmap_(NULL), planner_(), initialized_(false) {}

    RRTPlannerROS::RRTPlannerROS(std::string name, 
        costmap_2d::Costmap2DROS *costmap): costmap_(NULL), 
                              planner_(), initialized_(false) {
            
            initialize(name, costmap);
    }

    RRTPlannerROS::RRTPlannerROS(std::string name, 
        costmap_2d::Costmap2DROS *costmap, std::string global_frame): 
                      costmap_(NULL), planner_(), initialized_(false) {
            
            initialize(name, costmap, global_frame);
    }

    void RRTPlannerROS::initialize(std::string name, 
            costmap_2d::Costmap2DROS *costmap, std::string global_frame) {
        
        if(!initialized_) {
            
            costmap_ = costmap->getCostmap();
            global_frame_ = global_frame;

            ros::NodeHandle nh("~/" + name);         
            nh.param("goal_tolerance", params_.goal_tolerance, 0.15);
            nh.param("rrt/step", params_.step, 0.15);
            nh.param("rrt/min_num_nodes", params_.min_num_nodes, 5000);
            nh.param("rrt/max_num_nodes", params_.max_num_nodes, 30000);

            plan_pub_ = nh.advertise<nav_msgs::Path>("global_plan", 1);
            
            tree_pub_ = nh.advertise<visualization_msgs::Marker>("rrt_tree", 1);

            planner_ = std::shared_ptr<RRTPlanner>(new RRTPlanner(costmap, params_));
            initialized_ = true;
        }
        else {

            ROS_WARN("This planner has already been initialized, you can't call it twice, doing nothing");
        }
    }

    void RRTPlannerROS::initialize(std::string name, costmap_2d::Costmap2DROS *costmap) {

        initialize(name, costmap, costmap->getGlobalFrameID());
    }

    bool RRTPlannerROS::makePlan(const geometry_msgs::PoseStamped& start,
                                    const geometry_msgs::PoseStamped& goal,
                                        std::vector<geometry_msgs::PoseStamped>& plan) {

      if(!initialized_){
        ROS_ERROR("This planner has not been initialized yet, but it is being used, please call initialize() before use");
        return false;
      }

      // clear the plan, just in case
      plan.clear();

      // Create an empty plan vector to publish on failure
      std::vector<geometry_msgs::PoseStamped> empty_plan;

      if(start.header.frame_id != global_frame_){
        ROS_ERROR("The start pose passed to this planner must be in the %s frame. It is instead in the %s frame.", global_frame_.c_str(), start.header.frame_id.c_str());
        publishPlan(empty_plan); // Publish empty path to clear visualization
        return false;
      }

      if(goal.header.frame_id != global_frame_){
        ROS_ERROR("The goal pose passed to this planner must be in the %s frame. It is instead in the %s frame.", global_frame_.c_str(), goal.header.frame_id.c_str());
        publishPlan(empty_plan); // Publish empty path to clear visualization
        return false;
      }

      double world_start[2];
      world_start[0] = start.pose.position.x;
      world_start[1] = start.pose.position.y;

      unsigned int map_x, map_y;
      if(!costmap_->worldToMap(world_start[0], world_start[1], map_x, map_y)) {

        ROS_WARN_THROTTLE(1.0, "The robot's start position is off the global costmap. Planning will always fail, are you sure the robot has been properly localized?");
        publishPlan(empty_plan); // Publish empty path to clear visualization
        return false;
      }

      double world_goal[2];
      world_goal[0] = goal.pose.position.x;
      world_goal[1] = goal.pose.position.y;

      if(!costmap_->worldToMap(world_goal[0], world_goal[1], map_x, map_y)) {

          ROS_WARN_THROTTLE(1.0, "The goal sent to the planner is off the global costmap. Planning will always fail to this goal.");
          publishPlan(empty_plan); // Publish empty path to clear visualization
          return false;
      }

      ROS_INFO("[RRTPlanner] Current Position: (%.2lf, %.2lf)", world_start[0], world_start[1]);
      ROS_INFO("[RRTPlanner] GOAL Position: (%.2lf, %.2lf)", world_goal[0], world_goal[1]);

      planner_->setStart(world_start);
      planner_->setGoal(world_goal);

      bool path_found = planner_->planPath();
      publishTree();

      if( path_found ){
        ROS_INFO("[RRTPlanner] Found a path!");
        plan_time_ = ros::Time::now();

        rrt_tree_ = planner_->getTree();
        current_id_ = rrt_tree_.size() - 1;

        pose_stamped_.header.stamp = plan_time_;
        pose_stamped_.header.frame_id = global_frame_;

        pose_stamped_.pose.orientation = goal.pose.orientation;

        while (current_id_ != 0) {

          pose_stamped_.pose.position.x = rrt_tree_[current_id_].pos[0];
          pose_stamped_.pose.position.y = rrt_tree_[current_id_].pos[1];
          pose_stamped_.pose.position.z = 0.;
          plan.push_back(pose_stamped_);

          prev_id_ = current_id_;
          current_id_ = rrt_tree_[current_id_].parent_id;

          dy_ = rrt_tree_[prev_id_].pos[1] - rrt_tree_[current_id_].pos[1];
          dx_ = rrt_tree_[prev_id_].pos[0] - rrt_tree_[current_id_].pos[0];

          yaw_ = atan2(dy_, dx_);
          quat_tf_.setRPY(0., 0., yaw_);
          quat_msg_ = tf2::toMsg(quat_tf_);
          pose_stamped_.pose.orientation = quat_msg_;
        }

        pose_stamped_.pose.position.x = rrt_tree_[0].pos[0];
        pose_stamped_.pose.position.y = rrt_tree_[0].pos[1];
        pose_stamped_.pose.position.z = 0.;
        pose_stamped_.pose.orientation = start.pose.orientation;
        plan.push_back(pose_stamped_);

        std::reverse(plan.begin(), plan.end());
        publishPlan(plan);

        return true;

      } else {

        ROS_WARN("[RRTPlanner] Failed to find a path.");
        publishPlan(empty_plan); // Publish empty path to clear visualization
        return false;
      }
  }

  void RRTPlannerROS::publishPlan(const std::vector<geometry_msgs::PoseStamped>& path) {

    if(!initialized_){
      ROS_ERROR("This planner has not been initialized yet, but it is being used, please call initialize() before use");
      return;
    }

    nav_msgs::Path gui_path;
    gui_path.poses.resize(path.size());

    if(path.empty()) {
    	gui_path.header.frame_id = global_frame_;
        gui_path.header.stamp = ros::Time::now();
    } else {
      gui_path.header.frame_id = path[0].header.frame_id;
      gui_path.header.stamp = path[0].header.stamp;
    }

    for(unsigned int i = 0; i < path.size(); i++) {
      gui_path.poses[i] = path[i];
    }

    plan_pub_.publish(gui_path);
  }

  void RRTPlannerROS::publishTree() {
    visualization_msgs::Marker tree_marker;
    tree_marker.header.frame_id = global_frame_;
    tree_marker.header.stamp = ros::Time::now();
    tree_marker.ns = "rrt_tree";
    tree_marker.id = 0;
    tree_marker.type = visualization_msgs::Marker::LINE_LIST;
    tree_marker.action = visualization_msgs::Marker::ADD;
    tree_marker.pose.orientation.w = 1.0;

    tree_marker.scale.x = 0.01;

    tree_marker.color.b = 1.0;
    tree_marker.color.a = 0.5;

    const std::vector<Node>& tree = planner_->getTree();

    for (size_t i = 1; i < tree.size(); ++i) {
        const Node& parent_node = tree[tree[i].parent_id];
        
        geometry_msgs::Point p_child, p_parent;
        p_child.x = tree[i].pos[0];
        p_child.y = tree[i].pos[1];
        p_child.z = 0.0;
        
        p_parent.x = parent_node.pos[0];
        p_parent.y = parent_node.pos[1];
        p_parent.z = 0.0;
        
        tree_marker.points.push_back(p_parent);
        tree_marker.points.push_back(p_child);
    }
    
    tree_pub_.publish(tree_marker);
  }
};